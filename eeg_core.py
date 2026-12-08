"""
Ядро детектора патологической ЭЭГ (версия для демонстрации, Hugging Face Space).

Предобработка совпадает с обучением:
    21 референтный канал (имена TUH) -> усреднённый референт -> полосовой фильтр 0,5-40 Гц ->
    250 Гц -> окна по 60 с (первые 11 минут) -> ограничение ±800 мкВ -> поканальная стандартизация
    (статистика обучающей выборки TUH) -> ансамбль из 5 сетей CNNTCN (+ возраст и пол) -> калибровка.

Исследовательский прототип. Не является медицинским изделием.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import mne
import numpy as np
import torch
import torch.nn as nn

from models import MODELS

mne.set_log_level("ERROR")

HERE = Path(__file__).resolve().parent
BUNDLE_DIR = HERE / "model_bundle"

SFREQ = 250.0
WINDOW_S = 60.0
N_SAMPLES = 15000

CHANNELS = [
    "EEG A1-REF", "EEG A2-REF", "EEG C3-REF", "EEG C4-REF", "EEG CZ-REF",
    "EEG F3-REF", "EEG F4-REF", "EEG F7-REF", "EEG F8-REF", "EEG FP1-REF",
    "EEG FP2-REF", "EEG FZ-REF", "EEG O1-REF", "EEG O2-REF", "EEG P3-REF",
    "EEG P4-REF", "EEG PZ-REF", "EEG T3-REF", "EEG T4-REF", "EEG T5-REF",
    "EEG T6-REF",
]
ELECTRODES = [c.replace("EEG ", "").replace("-REF", "") for c in CHANNELS]

# Новые названия 10-10 -> старые 10-20, используемые в TUH
ALIASES = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6", "M1": "A1", "M2": "A2"}
OPTIONAL = {"A1", "A2"}


# --------------------------------------------------------------------------- каналы
def _electrode_of(name: str) -> str | None:
    """'EEG FP1-REF' -> 'FP1', 'Fp1-LE' -> 'FP1', 'T7' -> 'T3'. None для биполярных/не-ЭЭГ каналов."""
    n = name.upper().strip()
    n = re.sub(r"^(EEG|EOG|ECG|EKG|EMG)\s*", "", n).strip()
    parts = re.split(r"[-–]", n)
    if len(parts) == 2:
        ref = parts[1].strip()
        if ref not in {"REF", "LE", "AR", "AVG", "AV", "A1A2", "M1M2", "CAR", "AVERAGE", "LINKED", ""}:
            return None
    e = parts[0].strip().replace(" ", "")
    return ALIASES.get(e, e)


@dataclass
class ChannelReport:
    mapping: dict = field(default_factory=dict)
    missing: list = field(default_factory=list)
    bipolar: bool = False
    original: list = field(default_factory=list)


def match_channels(ch_names: list[str]) -> ChannelReport:
    rep = ChannelReport(original=list(ch_names))
    found = {}
    bipolar_count = 0
    for ch in ch_names:
        e = _electrode_of(ch)
        if e is None:
            if re.match(r"^(EEG\s*)?[A-Z]{1,2}\d?Z?\d?\s*-\s*[A-Z]{1,2}\d?Z?\d?$", ch.upper().strip()):
                bipolar_count += 1
            continue
        e = e.upper()
        if e in ELECTRODES and e not in found:
            found[e] = ch
    rep.mapping = found
    rep.missing = [e for e in ELECTRODES if e not in found]
    rep.bipolar = bipolar_count >= 8 and len(found) < 10
    return rep


class InputError(ValueError):
    """Запись не может быть проанализирована этой моделью."""


# --------------------------------------------------------------------------- предобработка
@dataclass
class Prepared:
    windows: np.ndarray   # (n_windows, 21, 15000), вольты, без стандартизации
    duration_s: float
    sfreq_original: float
    report: ChannelReport
    warnings: list


def prepare_recording(path: str | Path, max_minutes: int = 11) -> Prepared:
    warnings = []
    try:
        raw = mne.io.read_raw_edf(str(path), preload=False, verbose="ERROR")
    except Exception as exc:  # noqa: BLE001
        raise InputError(f"Не удалось прочитать файл как EDF/EDF+: {exc}") from exc

    rep = match_channels(raw.ch_names)
    if rep.bipolar:
        raise InputError(
            "Запись сохранена в биполярном монтаже (каналы вида FP1-F7, F7-T3 ...). Модель обучена на "
            "референтных отведениях (каждый электрод относительно общего референта, например FP1-REF). "
            "Экспортируйте запись из программы ЭЭГ в референтном (монополярном) монтаже и загрузите снова."
        )
    hard_missing = [e for e in rep.missing if e not in OPTIONAL]
    if hard_missing:
        raise InputError(
            "Не найдены электроды, необходимые модели: " + ", ".join(hard_missing)
            + ". Нужны 19 стандартных электродов системы 10-20 (и A1/A2, если есть)."
        )
    if rep.missing:
        warnings.append(
            f"Ушные электроды {', '.join(rep.missing)} отсутствуют и заменены нулями. Модель всегда "
            "обучалась с ними, поэтому результат менее надёжен."
        )

    sf = raw.info["sfreq"]
    dur = raw.times[-1]
    if dur < WINDOW_S:
        raise InputError(f"Длительность записи всего {dur:.0f} с; модели нужно не меньше 60 с.")

    need_s = min(dur, max_minutes * 60.0) + 20.0  # запас, чтобы фильтр не искажал конец
    raw.crop(tmax=min(dur, need_s))
    raw.pick([rep.mapping[e] for e in ELECTRODES if e in rep.mapping])
    raw.load_data()
    raw.set_channel_types({c: "eeg" for c in raw.ch_names})

    if rep.missing:
        info = mne.create_info([f"__{e}" for e in rep.missing], sf, ch_types="eeg")
        raw.add_channels([mne.io.RawArray(np.zeros((len(rep.missing), raw.n_times)), info)],
                         force_update_info=True)
    raw.reorder_channels([rep.mapping.get(e, f"__{e}") for e in ELECTRODES])

    raw.set_eeg_reference(verbose="ERROR")
    raw.filter(l_freq=0.5, h_freq=40, verbose="ERROR")
    if abs(sf - SFREQ) > 1e-6:
        raw.resample(SFREQ, verbose="ERROR")
        warnings.append(f"Частота дискретизации приведена с {sf:g} Гц к 250 Гц (как в обучающих данных TUH).")

    data = raw.get_data().astype(np.float32)
    n_win = int(min(dur, max_minutes * 60.0) // WINDOW_S)
    n_win = max(1, min(n_win, data.shape[1] // N_SAMPLES))
    windows = np.stack([data[:, i * N_SAMPLES:(i + 1) * N_SAMPLES] for i in range(n_win)])
    return Prepared(windows, dur, sf, rep, warnings)


def read_edf_age_sex(path) -> tuple[int | None, str | None]:
    """Возраст и пол из поля пациента EDF (TUH пишет там 'Age:NN' и M/F)."""
    try:
        head = open(path, "rb").read(88).decode("latin-1")
    except OSError:
        return None, None
    m = re.search(r"Age:(\d+)", head)
    age = int(m.group(1)) if m and 0 <= int(m.group(1)) <= 110 else None
    parts = head[8:].split()
    sex = parts[1] if len(parts) > 1 and parts[1] in ("M", "F") else None
    return age, sex


# --------------------------------------------------------------------------- модель
class _Ensemble(nn.Module):
    """Средний логит всех сетей ансамбля."""

    def __init__(self, members, metas):
        super().__init__()
        self.members = nn.ModuleList(members)
        self.metas = metas

    def forward(self, x):
        outs = []
        for m, meta in zip(self.members, self.metas):
            mt = None if meta is None else meta.to(x.device).expand(x.shape[0], -1)
            outs.append(m(x, mt))
        return torch.stack(outs, 0).mean(0)


class ModelBundle:
    def __init__(self, path: Path = BUNDLE_DIR, device: str = "cpu"):
        self.cfg = json.loads((Path(path) / "bundle.json").read_text(encoding="utf-8"))
        self.device = device
        self.members = []
        for mem in self.cfg["members"]:
            m = MODELS[mem["arch"]](meta_dim=2 if mem["age"] else 0)
            m.load_state_dict(torch.load(Path(path) / mem["file"], map_location=device, weights_only=True))
            m.eval().to(device)
            self.members.append(m)
        mem0 = self.cfg["members"][0]
        self.mean = np.asarray(mem0["scaler_mean_uv"], np.float32)
        self.std = np.asarray(mem0["scaler_std_uv"], np.float32)
        self.clip = mem0["clip"]
        self.minutes = self.cfg["minutes"]
        self.uses_age = self.cfg["uses_age"]
        self.a, self.b = self.cfg["calibration"]["a"], self.cfg["calibration"]["b"]

    def prepare(self, windows_volts: np.ndarray) -> np.ndarray:
        x = windows_volts.astype(np.float32) * 1e6
        if self.clip:
            x = np.clip(x, -self.clip, self.clip)
        return ((x - self.mean[None, :, None]) / self.std[None, :, None]).astype(np.float32)

    def ensemble(self, age=None, sex=None) -> nn.Module:
        a = (age if age is not None else 50) / 100.0
        s = 1.0 if sex == "F" else 0.0
        t = torch.tensor([[a, s]], dtype=torch.float32)
        return _Ensemble(self.members, [t if mem["age"] else None for mem in self.cfg["members"]]).eval()

    @torch.no_grad()
    def window_logits(self, x: np.ndarray, age=None, sex=None) -> np.ndarray:
        ens = self.ensemble(age, sex)
        return np.concatenate([ens(torch.from_numpy(x[i:i + 16]).to(self.device)).squeeze(-1).cpu().numpy()
                               for i in range(0, len(x), 16)])

    def calibrated(self, logit):
        return 1.0 / (1.0 + np.exp(-(self.a * np.asarray(logit) + self.b)))


# --------------------------------------------------------------------------- объяснение
def saliency(model: nn.Module, x_one: np.ndarray, steps: int = 16, device: str = "cpu") -> np.ndarray:
    """Интегрированные градиенты для одного окна -> массив (21, 15000).

    Положительные значения сдвигали предсказание в сторону «патология». Это объяснение решения сети,
    а не клиническая локализация.
    """
    x = torch.from_numpy(x_one[None]).to(device)
    baseline = torch.zeros_like(x)
    total = torch.zeros_like(x)
    rnns = [m for m in model.modules() if isinstance(m, nn.RNNBase)]
    for m in rnns:
        m.train()
    try:
        for a in torch.linspace(1.0 / steps, 1.0, steps):
            xi = (baseline + a * (x - baseline)).requires_grad_(True)
            (g,) = torch.autograd.grad(model(xi).sum(), xi)
            total += g
    finally:
        for m in rnns:
            m.eval()
    return ((x - baseline) * total / steps)[0].detach().cpu().numpy()


def summarize_saliency(attr: np.ndarray, seconds_per_bin: float = 2.0):
    pos = np.clip(attr, 0, None)
    per_ch = pos.sum(axis=1)
    per_ch = per_ch / (per_ch.sum() + 1e-12)
    bin_len = int(seconds_per_bin * SFREQ)
    n_bins = attr.shape[1] // bin_len
    heat = pos[:, : n_bins * bin_len].reshape(attr.shape[0], n_bins, bin_len).sum(axis=2)
    heat = heat / (heat.max() + 1e-12)
    return per_ch, heat
