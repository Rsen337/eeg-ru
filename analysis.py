"""
Классические количественные показатели ЭЭГ (не зависят от нейросети).

Один и тот же код применяется к загруженной записи и к нормальным записям TUH, по которым
построены референсные диапазоны (reference.json), поэтому значения сопоставимы.

Вход везде: окна (n_окон, 21, 15000) в микровольтах, усреднённый референт, 0,5-40 Гц, 250 Гц.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SFREQ = 250
EPOCH = 1000  # 4 с -> разрешение 0,25 Гц
ELECTRODES = ["A1", "A2", "C3", "C4", "CZ", "F3", "F4", "F7", "F8", "FP1", "FP2", "FZ", "O1", "O2",
              "P3", "P4", "PZ", "T3", "T4", "T5", "T6"]
IDX = {e: i for i, e in enumerate(ELECTRODES)}
SCALP = [i for i, e in enumerate(ELECTRODES) if e not in ("A1", "A2")]
BANDS = {"delta": (1.0, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0)}
PAIRS = [("FP1", "FP2"), ("F3", "F4"), ("F7", "F8"), ("C3", "C4"), ("T3", "T4"), ("T5", "T6"),
         ("P3", "P4"), ("O1", "O2")]
ARTIFACT_UV = 300.0  # размах за 4 с, выше которого отрезок считается артефактом
FLAT_UV = 1.0        # СКО, ниже которого канал считается «молчащим»
FREQS = np.fft.rfftfreq(EPOCH, 1 / SFREQ)
AGE_GROUPS = [(0, 17), (18, 39), (40, 59), (60, 74), (75, 120)]


def _spectra(windows_uv: np.ndarray):
    """Спектры 4-секундных отрезков (Ханн): psd (отрезки, 21, частоты до 40 Гц), размах, СКО."""
    w = np.hanning(EPOCH).astype(np.float32)
    norm = SFREQ * float((w ** 2).sum())
    keep = FREQS <= 40.0
    psd, ptp, sd = [], [], []
    for win in windows_uv:
        ep = win.reshape(21, -1, EPOCH).transpose(1, 0, 2).astype(np.float32)
        ptp.append(ep.max(-1) - ep.min(-1))
        sd.append(ep.std(-1))
        f = np.fft.rfft((ep - ep.mean(-1, keepdims=True)) * w, axis=-1)[..., keep]
        psd.append((2 * np.abs(f) ** 2 / norm).astype(np.float32))
    return np.concatenate(psd), np.concatenate(ptp), np.concatenate(sd)


def _band(psd, lo, hi):
    f = FREQS[FREQS <= 40.0]
    return psd[..., (f >= lo) & (f < hi)].sum(-1) * (f[1] - f[0])


def _posterior_rhythm(psd_occ: np.ndarray):
    """Пик затылочного ритма (O1/O2) над фоном 1/f. Возвращает (частота | None, выраженность в дБ)."""
    f = FREQS[FREQS <= 40.0]
    if len(psd_occ) < 5:
        return None, 0.0
    # четверть отрезков, где ритм 6-13 Гц выражен сильнее всего (вероятнее всего глаза закрыты)
    rel = _band(psd_occ, 6, 13) / (_band(psd_occ, 1, 30) + 1e-9)
    best = np.argsort(rel)[-max(5, len(rel) // 4):]
    s = 10 * np.log10(np.median(psd_occ[best], axis=0) + 1e-6)
    fit = ((f >= 2) & (f <= 4.5)) | ((f >= 15) & (f <= 28))
    k = np.polyfit(np.log10(f[fit]), s[fit], 1)
    r = np.full_like(s, -99.0)
    r[1:] = s[1:] - np.polyval(k, np.log10(f[1:]))
    r = np.convolve(r, [0.25, 0.5, 0.25], mode="same")
    cand = [i for i in np.where((f >= 5) & (f <= 13.5))[0] if r[i] >= r[i - 1] and r[i] >= r[i + 1]]
    if not cand:
        return None, 0.0
    i = max(cand, key=lambda j: r[j])
    if r[i] < 3.0:
        return None, float(max(r[i], 0))
    near = slice(i - 2, i + 3)  # центр тяжести пика, точнее шага 0,25 Гц
    w = np.clip(r[near], 0, None)
    return float((f[near] * w).sum() / w.sum()), float(r[i])


def measure(windows_uv: np.ndarray, missing=()) -> dict:
    """Показатели всей записи."""
    psd, ptp, sd = _spectra(windows_uv)
    use = [i for i in SCALP if ELECTRODES[i] not in missing]
    bad = (ptp > ARTIFACT_UV) | (sd < FLAT_UV)
    good_frac = 1 - bad.mean(0)
    # средний спектр канала по чистым отрезкам (если чистых почти нет - по всем)
    mean_psd = np.stack([
        psd[~bad[:, c], c].mean(0) if (~bad[:, c]).sum() >= 5 else psd[:, c].mean(0) for c in range(21)])
    total = _band(mean_psd, 1, 30) + 1e-9
    abs_b = {b: _band(mean_psd, *r) for b, r in BANDS.items()}
    rel_b = {b: v / total for b, v in abs_b.items()}

    occ = [IDX["O1"], IDX["O2"]]
    ok = ~bad[:, occ].any(1)
    occ_psd = psd[ok][:, occ].mean(1) if ok.sum() >= 5 else psd[:, occ].mean(1)
    pdr, pdr_db = _posterior_rhythm(occ_psd)

    def asym(v):  # (Л - П) / (Л + П), от -1 до 1
        return {f"{a}-{b}": float((v[IDX[a]] - v[IDX[b]]) / (v[IDX[a]] + v[IDX[b]] + 1e-9)) for a, b in PAIRS}

    slow = abs_b["delta"] + abs_b["theta"]
    a_slow, a_tot = asym(slow), asym(total)
    mean_rel = {b: float(np.mean([rel_b[b][i] for i in use])) for b in BANDS}
    f = FREQS[FREQS <= 40.0]
    return {
        "pdr": pdr, "pdr_db": pdr_db,
        **{f"rel_{b}": mean_rel[b] for b in BANDS},
        "slow_ratio": (mean_rel["delta"] + mean_rel["theta"]) / (mean_rel["alpha"] + mean_rel["beta"] + 1e-9),
        "amp": float(np.sqrt(np.median(total[use]))),
        "asym_slow": float(max(abs(v) for v in a_slow.values())),
        "asym_total": float(max(abs(v) for v in a_tot.values())),
        "artifact": float(bad[:, use].mean()),
        # подробности для графиков
        "asym_slow_pairs": a_slow, "asym_total_pairs": a_tot,
        "topo": {b: [float(x) for x in rel_b[b]] for b in BANDS},
        "good_frac": [float(x) for x in good_frac],
        "freqs": f, "psd_occ": occ_psd.mean(0), "psd_all": mean_psd[use].mean(0),
        "epoch_bad": bad,
    }


SCALARS = ["pdr", "rel_delta", "rel_theta", "rel_alpha", "rel_beta", "slow_ratio", "amp", "asym_slow",
           "asym_total", "artifact"]


def age_group(age: int) -> int:
    for i, (lo, hi) in enumerate(AGE_GROUPS):
        if lo <= age <= hi:
            return i
    return len(AGE_GROUPS) - 1


def load_reference() -> dict:
    return json.loads((Path(__file__).resolve().parent / "reference.json").read_text(encoding="utf-8"))
