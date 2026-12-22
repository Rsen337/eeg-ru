"""Подготовка данных для визуальных компонентов (web/*.js) и текстовых пояснений."""
from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import streamlit.components.v1 as components

import analysis as A

WEB = Path(__file__).resolve().parent / "web"
NICE = {"FP1": "Fp1", "FP2": "Fp2", "FZ": "Fz", "CZ": "Cz", "PZ": "Pz"}
LEFT = ["FP1", "F3", "F7", "C3", "T3", "T5", "P3", "O1", "A1"]
RIGHT = ["FP2", "F4", "F8", "C4", "T4", "T6", "P4", "O2", "A2"]
COL_PATH, COL_NORM, COL_MID = "#dc3c3d", "#257de0", "#b57a00"


def nice(e: str) -> str:
    return NICE.get(e, e)


def num(x: float, d: int = 0) -> str:
    return f"{x:.{d}f}".replace(".", ",").replace("-", "−")


def pct(x: float, d: int = 0) -> str:
    return num(100 * x, d) + " %"


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def _i16(uv: np.ndarray) -> str:
    return _b64(np.clip(np.round(uv * 10), -32767, 32767).astype("<i2"))


def _r(a, d=3):
    return np.round(np.asarray(a, float), d).tolist()


def page(name: str, data: dict) -> str:
    """Собрать компонент в одну самостоятельную HTML-страницу."""
    css = (WEB / "common.css").read_text("utf-8") + (WEB / f"{name}.css").read_text("utf-8")
    js = (WEB / "common.js").read_text("utf-8") + (WEB / f"{name}.js").read_text("utf-8")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return (f"<!doctype html><html lang='ru'><meta charset='utf-8'><style>{css}</style><div id='root'></div>"
                    f"<script>(()=>{{const D={payload};{js}}})()</script></html>")


def show(name: str, data: dict, height: int):
    components.html(page(name, data), height=height)  # точную высоту фрейм подгоняет сам


def verdict(p: float, cut: float):
    lo, hi = max(0.0, cut - 0.15), min(1.0, cut + 0.15)
    if p >= hi:
        return "Вероятно, патология", COL_PATH
    if p <= lo:
        return "Вероятно, норма", COL_NORM
    if p >= cut:
        return "Скорее патология - нужна оценка врача", COL_MID
    return "Скорее норма - нужна оценка врача", COL_MID


# --------------------------------------------------------------------------- данные компонентов
def pipeline_data(prep, bundle, X, acts, net_p, win_p, p, cut, uid) -> dict:
    d = prep.demo
    uv = prep.windows * 1e6
    sec = uv[:, A.SCALP].reshape(len(uv), len(A.SCALP), 60, -1)
    env = np.median(sec.max(-1) - sec.min(-1), axis=1).ravel()
    clip = float(bundle.clip or 0)
    db = lambda q: 10 * np.log10(np.maximum(q, 1e-4))  # noqa: E731
    f, praw = d["f_raw"], db(d["p_raw"])
    mains = None
    for m in (50, 60):
        i = int(np.argmin(np.abs(f - m)))
        if f[-1] >= m + 4 and praw[i - 1:i + 2].max() - np.median(praw[(np.abs(f - m) > 2) & (np.abs(f - m) < 5)]) > 6:
            mains = m
    example = next(((ch, e) for e, ch in prep.report.mapping.items() if e == "FP1"),
                   next((ch, e) for e, ch in prep.report.mapping.items()))
    return {
        "id": uid, "n_ch": len(prep.report.original), "sf": float(prep.sfreq_original), "dur": float(prep.duration_s),
        "missing": prep.report.missing, "example": example, "raw": _i16(d["raw"]), "clean": _i16(d["clean"]),
        "f_raw": _r(f, 2), "p_raw": _r(praw, 1), "f_clean": _r(d["f_clean"], 2), "p_clean": _r(db(d["p_clean"]), 1),
        "mains": mains, "env": _r(env, 1), "clip": clip, "clipped": float((np.abs(uv) > clip).mean()) if clip else 0.0,
        "acts": [{"n": n, "r": a.shape[0], "c": a.shape[1], "d": _b64((a * 255).astype(np.uint8))} for n, a in acts],
        "params": bundle.n_params(), "nets": len(net_p), "net": _r(net_p), "win": _r(win_p), "top": int(np.argmax(win_p)),
        "p": round(p, 4), "cut": round(cut, 4), "label": verdict(p, cut)[0],
    }


def similar_text(p: float, hist: dict) -> str:
    n, a = np.array(hist["normal"]), np.array(hist["abnormal"])
    b = min(int(p * 20), 19)
    lo, hi = max(0, b - 1), min(19, b + 1)
    while (n + a)[lo:hi + 1].sum() < 15:
        lo, hi = max(0, lo - 1), min(19, hi + 1)
    tot, ab = int((n + a)[lo:hi + 1].sum()), int(a[lo:hi + 1].sum())
    return (f"Среди проверочных записей с похожей оценкой ({lo * 5}-{hi * 5 + 5} %) врачи признали "
            f"патологическими {ab} из {tot}.")


def result_data(bundle, det, net_p, win_p, p, cut, ref, truth) -> dict:
    curve = bundle.a * det["curve"] + bundle.b - np.log(cut / (1 - cut))
    curve = curve.reshape(len(curve), 25, -1).mean(-1).ravel()  # шаг 2,4 с
    label, colour = verdict(p, cut)
    t = None
    if truth != "не указано":
        ok = (p >= cut) == (truth == "патология")
        t = f"Известное заключение: {truth}. Модель {'права ✅' if ok else 'ошиблась ❌'}"
    return {"p": round(p, 4), "cut": round(cut, 4), "label": label, "colour": colour, "truth": t, "net": _r(net_p),
            "win": _r(win_p), "curve": _r(curve, 2), "hist": ref["eval_hist"], "similar": similar_text(p, ref["eval_hist"])}


def viewer_data(win_uv: np.ndarray, per_ch, heat) -> dict:
    sig = win_uv.reshape(21, -1, 2).mean(-1)  # 125 Гц; выше 40 Гц сигнала уже нет
    s1 = sig[A.SCALP].reshape(len(A.SCALP), 60, -1)
    scale = np.median(s1.max(-1) - s1.min(-1)) * 1.7  # медиана не зависит от артефактов
    uv = min([20, 30, 50, 70, 100, 150, 200, 300, 500], key=lambda v: abs(np.log(v / max(scale, 1))))
    side = lambda s: float(sum(per_ch[A.IDX[e]] for e in s))  # noqa: E731
    return {"sig": _i16(sig), "uv": uv, "heat": _r(heat, 2), "per": _r(per_ch, 4), "lr": [side(LEFT), side(RIGHT)]}


ITEMS = [  # ключ, название, единица, множитель, знаков, лог. шкала, пояснение
    ("pdr", "Затылочный ритм", "Гц", 1, 1, False,
     "Основной ритм над затылком. У взрослых обычно 8-12 Гц; замедление - один из частых признаков патологии."),
    ("slow_ratio", "Медленные / быстрые ритмы", "", 1, 2, True,
     "Во сколько раз дельта и тета сильнее альфа и бета. Растёт при патологии, но и во сне."),
    ("rel_delta", "Дельта, 1-4 Гц", "%", 100, 0, False,
     "Самые медленные волны. Много во сне и при повреждениях мозга; движения глаз тоже попадают сюда."),
    ("rel_theta", "Тета, 4-8 Гц", "%", 100, 0, False, "Усиливается при сонливости и при общем замедлении ЭЭГ."),
    ("rel_alpha", "Альфа, 8-13 Гц", "%", 100, 0, False,
     "Ритм спокойного бодрствования с закрытыми глазами. Снижается при открытых глазах и во сне."),
    ("rel_beta", "Бета, 13-30 Гц", "%", 100, 0, False,
     "Быстрые волны. Усиливаются при напряжении мышц и от некоторых лекарств."),
    ("amp", "Амплитуда", "мкВ", 1, 1, False, "Среднеквадратичное значение сигнала в полосе 1-30 Гц."),
    ("asym_slow", "Наибольшая асимметрия", "%", 100, 0, False,
     "Самая большая разница медленной активности между парными электродами слева и справа."),
    ("artifact", "Артефакты", "%", 100, 1, False,
     "Доля отрезков, где размах больше 300 мкВ или сигнала нет. Чем их больше, тем менее надёжен результат."),
]


SHORT = {"pdr": "частота затылочного ритма", "slow_ratio": "отношение медленных ритмов к быстрым", "rel_delta": "доля дельты",
         "rel_theta": "доля теты", "rel_alpha": "доля альфы", "rel_beta": "доля беты", "amp": "амплитуда", "asym_slow": "асимметрия"}


def measure_items(m: dict, group: dict) -> list:
    ref, out = group.get("pct"), []
    for key, name, unit, k, d, log, note in ITEMS:
        v = m[key]
        if v is None:
            out.append({"name": name, "text": "не выделен", "unit": "", "status": "none", "verdict": None, "p": None, "key": key,
                        "value": None, "note": "Устойчивого ритма над затылком не найдено. Так бывает при открытых глазах, "
                                               "сонливости, артефактах и при патологии."})
            continue
        it = {"key": key, "name": name, "text": num(v * k, d), "unit": unit, "value": v * k, "log": log, "note": note,
              "status": "none", "verdict": None, "p": None}
        if ref:
            r = ref[key]
            it["p"] = [q * k for q in r["p"]]
            it["ends"] = [num(it["p"][0], d), num(it["p"][4], d)]
            if v > r["p"][4]:
                it.update(status="above", verdict="Выше, чем у 95 % нормальных записей", abn=r["abn_high"])
            elif v < r["p"][0]:
                it.update(status="below", verdict="Ниже, чем у 95 % нормальных записей", abn=r["abn_low"])
            else:
                it.update(status="in", verdict="В обычных пределах")
            if it["status"] != "in":
                it["note"] = f"Так же у {pct(it['abn'])} патологических записей TUH этого возраста. " + note
        out.append(it)
    return out


def measures_data(m: dict, group: dict, ref: dict) -> dict:
    has = "pct" in group
    f = np.asarray(m["freqs"])
    keep = (f >= 1) & (f <= 30)
    s = m["psd_all"][keep]
    d = {"items": measure_items(m, group), "ref": has, "mean": {b: m[f"rel_{b}"] for b in A.BANDS},
         "topo": {b: _r(v) for b, v in m["topo"].items()}, "asym": {k: round(v, 3) for k, v in m["asym_slow_pairs"].items()},
         "f": ref["spec_freqs"], "spec": _r(10 * np.log10(s / (s.sum() * 0.25 + 1e-9) + 1e-9), 2)}
    if has:
        d.update(refmean={b: group["pct"][f"rel_{b}"]["p"][2] for b in A.BANDS}, refTopo=group["topo"], refSpec=group["spec"])
    return d


# --------------------------------------------------------------------------- пояснения словами
def explanation(p, cut, net_p, win_p, m, items, prep, age_known: bool, ref: dict) -> tuple[list, list]:
    """(что получилось, на что обратить внимание) - только из реальных чисел этой записи."""
    nets = np.asarray(net_p["rec"])
    votes, n = int((nets >= cut).sum()), len(nets)
    hot, nw = int((np.asarray(win_p) >= cut).sum()), len(win_p)
    top = int(np.argmax(win_p))
    main = [f"Модель оценила вероятность патологии в **{pct(p)}**; это {'выше' if p >= cut else 'ниже'} порога {pct(cut)}."]
    if votes in (0, n):
        main.append(f"Все {n} сетей пришли к одному выводу: их оценки лежат между {pct(nets.min())} и {pct(nets.max())}.")
    else:
        main.append(f"Сети разошлись: за патологию {votes} из {n}, оценки от {pct(nets.min())} до {pct(nets.max())}.")
    if nw > 1:
        where = ("все минуты выше порога" if hot == nw else "ни одна минута не превысила порог" if hot == 0
                 else f"выше порога {hot} из {nw} минут")
        main.append(f"По времени: {where}; самая высокая оценка у {top + 1}-й минуты ({pct(max(win_p))}).")
    by = {i["key"]: i for i in items}
    out = [i for i in items if i["status"] in ("above", "below") and i["key"] != "artifact"]
    slow = [t for t, k, s in (("медленной активности больше обычного", "slow_ratio", "above"),
                              ("затылочный ритм медленнее обычного", "pdr", "below")) if by[k]["status"] == s]
    if by["slow_ratio"]["p"] is None:
        main.append("Для этого возраста в TUH слишком мало нормальных записей, поэтому измерения показаны без сравнения с нормой.")
    elif out:
        names = ", ".join(f"{SHORT[i['key']]} {'выше' if i['status'] == 'above' else 'ниже'} обычного" for i in out)
        main.append(f"Отдельные измерения, не связанные с сетью, выходят за обычные пределы: {names}.")
        k = len(out)
        main.append(f"Всего за пределами {k} из {len(SHORT)} измерений. {'Хотя бы одно' if k == 1 else f'Столько или больше'} "
                    f"бывает у {pct(ref['outside']['normal'][k])} нормальных и {pct(ref['outside']['abnormal'][k])} патологических записей TUH.")
    else:
        main.append("Отдельные измерения, не связанные с сетью, лежат в обычных для этого возраста пределах.")

    care = []
    if abs(p - cut) < 0.15:
        care.append("Оценка близка к порогу: такой результат ненадёжен, решать должен врач.")
    if votes not in (0, n):
        care.append("Сети не согласны между собой, это признак неопределённости.")
    if by["slow_ratio"]["p"] is not None:
        if p >= cut and not out:
            care.append("Модель видит патологию, но простые измерения обычные. Возможны короткие или локальные изменения "
                        "(например, эпилептиформные), которые средние значения не показывают, либо ложная тревога.")
        if p < cut and slow:
            care.append(f"Модель склоняется к норме, но {' и '.join(slow)}. Это может быть сон или "
                        "сонливость, но может быть и пропущенная патология.")
    if m["artifact"] > 0.05:
        care.append(f"Артефакты занимают {pct(m['artifact'])} записи (размах больше {A.ARTIFACT_UV:.0f} мкВ или нет сигнала); "
                    "у 95 % нормальных записей их меньше 6 %."
                    + (" Оценка и измерения ненадёжны." if m["artifact"] > 0.3 else ""))
    bad_min = m["epoch_bad"][:, A.SCALP].reshape(len(win_p), -1).mean(1)
    if len(win_p) > 1 and max(win_p) >= cut and bad_min[top] > 0.3:
        care.append(f"Самая высокая оценка пришлась на {top + 1}-ю минуту, где артефакты занимают {pct(bad_min[top])}: "
                    "модель могла принять их за патологию.")
    weak = [nice(A.ELECTRODES[i]) for i in A.SCALP if m["good_frac"][i] < 0.7 and A.ELECTRODES[i] not in prep.report.missing]
    if weak:
        care.append("Плохой сигнал на электродах: " + (", ".join(weak) if len(weak) < 12 else "почти на всех") + ".")
    if len(win_p) < 11:
        care.append(f"Запись короче 11 минут, оценка сделана по {len(win_p)} мин.")
    if not age_known:
        care.append("Возраста нет в файле. Проверьте, что он указан верно: модель и сравнение с нормой его учитывают.")
    care.append("Программа не знает, спал ли пациент, были ли открыты глаза и какие лекарства он принимал.")
    return main, care
