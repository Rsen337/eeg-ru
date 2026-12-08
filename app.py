"""
Детектор патологической ЭЭГ - демонстрационное веб-приложение (Streamlit, русский интерфейс).

Модель: ансамбль из 5 сетей CNNTCN (CNN-блоки + плотные TCN-слои) с входом «возраст и пол»,
обученный на корпусе TUH Abnormal EEG. Запись оценивается по первым 11 минутам, вероятность
откалибрована на валидационной выборке.

Запуск локально:  streamlit run app.py
Исследовательский прототип - НЕ медицинское изделие.
"""
import hashlib
import os
import re
import sys
import tempfile
from pathlib import Path

import matplotlib
import matplotlib.ticker
import numpy as np
import streamlit as st
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eeg_core as core  # noqa: E402

st.set_page_config(page_title="Детектор патологической ЭЭГ", page_icon="🧠", layout="wide")
torch.set_num_threads(max(1, os.cpu_count() or 1))
DEVICE = "cpu"

CUT_RU = {
    "0.50 (default)": ("Стандартный порог 50 %", "Сбалансированный режим."),
    "sensitivity ≥ 90% on validation": (
        "Скрининг: чувствительность ≥ 90 %",
        "Пропускает меньше патологических ЭЭГ, но чаще ошибочно отмечает нормальные."),
    "Youden (max sens+spec) on validation": (
        "Индекс Юдена (макс. чувствительность + специфичность)",
        "Порог, при котором сумма чувствительности и специфичности на валидации максимальна."),
}


@st.cache_resource
def get_bundle():
    return core.ModelBundle(device=DEVICE)


@st.cache_data(max_entries=4, show_spinner=False)
def prepare(file_hash: str, _data: bytes, minutes: int):
    """Чтение и предобработка EDF (кэшируется по содержимому файла)."""
    fd, tmp = tempfile.mkstemp(suffix=".edf")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(_data)
        return core.prepare_recording(tmp, max_minutes=minutes)
    finally:
        os.remove(tmp)  # загруженный файл не хранится


@st.cache_data(max_entries=8, show_spinner=False)
def score(file_hash: str, _x: np.ndarray, age, sex):
    return get_bundle().window_logits(_x, age, sex)


@st.cache_data(max_entries=16, show_spinner=False)
def explain_window(file_hash: str, _x_one: np.ndarray, age, sex, win_idx: int):
    attr = core.saliency(get_bundle().ensemble(age, sex), _x_one, device=DEVICE)
    return core.summarize_saliency(attr, seconds_per_bin=2.0)


def header_age_sex(data: bytes):
    head = data[:88].decode("latin-1", errors="ignore")
    m = re.search(r"Age:(\d+)", head)
    age = int(m.group(1)) if m and 0 <= int(m.group(1)) <= 110 else None
    parts = head[8:].split()
    sex = parts[1] if len(parts) > 1 and parts[1] in ("M", "F") else None
    return age, sex


def verdict(p, cut):
    lo, hi = max(0.0, cut - 0.15), min(1.0, cut + 0.15)
    if p >= hi:
        return "Вероятно, патология", "#c0392b"
    if p <= lo:
        return "Вероятно, норма", "#1e8449"
    if p >= cut:
        return "Скорее патология - нужна оценка врача", "#b9770e"
    return "Скорее норма - нужна оценка врача", "#b9770e"


bundle = get_bundle()
cfg = bundle.cfg

# ----------------------------------------------------------------- боковая панель
with st.sidebar:
    st.markdown(
        f"**Модель:** ансамбль из {len(bundle.members)} нейросетей **CNNTCN** (сверточные блоки + "
        f"плотно связанные TCN-слои) с учётом возраста и пола. Обучена на корпусе **TUH Abnormal EEG** "
        f"(2717 записей). Запись оценивается по первым **{bundle.minutes} минутам** (оценка каждой "
        f"минуты, затем среднее); вероятность **откалибрована**: 80 % означает, что примерно 80 % "
        f"таких записей действительно патологические."
    )
    cut_keys = list(cfg["cutoffs"])
    cut_key = st.selectbox("Порог решения", cut_keys, index=0,
                           format_func=lambda k: CUT_RU.get(k, (k,))[0])
    cut = float(cfg["cutoffs"][cut_key])
    st.caption(CUT_RU.get(cut_key, ("", ""))[1] + f" Порог: {cut:.0%}.")
    ce = (cfg.get("cutoff_eval_metrics") or {}).get(cut_key, cfg["eval_metrics"])
    st.subheader("Точность на тестовой выборке TUH (276 записей)")
    c1, c2 = st.columns(2)
    c1.metric("Точность", f"{ce['acc']:.1%}")
    c2.metric("ROC AUC", f"{cfg['eval_metrics']['auc']:.3f}")
    c1.metric("Чувствительность", f"{ce['sens']:.1%}")
    c2.metric("Специфичность", f"{ce['spec']:.1%}")
    st.caption("Тестовая выборка не использовалась ни при обучении, ни при выборе порога.")
    st.divider()
    explain = st.checkbox("Показать, на что смотрела модель (карта значимости)", value=True)
    st.divider()
    st.caption("⚠️ Исследовательский прототип. Не является медицинским изделием и не предназначен "
               "для постановки диагноза.")

# ----------------------------------------------------------------- ввод
st.title("🧠 Детектор патологической ЭЭГ")
st.write("Загрузите запись ЭЭГ в формате **EDF / EDF+** (референтный монтаж, 19 электродов системы 10-20, "
         "желательно A1/A2). Модель вернёт вероятность того, что запись **патологическая**.")

up = st.file_uploader("Файл ЭЭГ (.edf): перетащите его сюда или нажмите «Browse files»",
                      type=["edf"], accept_multiple_files=False)
if up is None:
    st.info("Файл обрабатывается только в памяти и не сохраняется.")
    st.stop()

data = up.getvalue()
fhash = hashlib.sha1(data).hexdigest()

h_age, h_sex = header_age_sex(data)
c1, c2, c3, _ = st.columns([1, 1, 2, 2])
age = c1.number_input("Возраст пациента", 0, 110, h_age if h_age is not None else 50,
                      help="Берётся из заголовка EDF, если он там есть. Модель учитывает возраст и пол.")
sex_ru = c2.selectbox("Пол", ["Ж", "М"], index=1 if h_sex == "M" else 0)
sex = "F" if sex_ru == "Ж" else "M"
truth = c3.selectbox("Известное заключение (необязательно, для проверки)",
                     ["не указано", "норма", "патология"])
if h_age is None:
    st.caption("Возраст не найден в заголовке файла - укажите его вручную.")

# ----------------------------------------------------------------- анализ
with st.spinner("Чтение и предобработка записи..."):
    try:
        prep = prepare(fhash, data, bundle.minutes)
    except core.InputError as e:
        st.error(str(e))
        st.stop()

X = bundle.prepare(prep.windows)
with st.spinner(f"Работают {len(bundle.members)} нейросетей..."):
    win_logits = score(fhash, X, int(age), sex)
probs = bundle.calibrated(win_logits)
p_main = float(bundle.calibrated(win_logits.mean()))
label, colour = verdict(p_main, cut)

st.subheader(up.name)
for w in prep.warnings:
    st.warning(w)

left, right = st.columns([1, 2])
with left:
    st.markdown(
        f"<div style='padding:1.2rem;border-radius:12px;border:2px solid {colour}'>"
        f"<div style='font-size:0.95rem;opacity:.8'>Вероятность патологической ЭЭГ</div>"
        f"<div style='font-size:2.8rem;font-weight:700;color:{colour};line-height:1.1;white-space:nowrap'>{p_main:.0%}</div>"
        f"<div style='font-size:1.1rem;font-weight:600;color:{colour}'>{label}</div>"
        f"<div style='font-size:0.8rem;opacity:.7'>порог решения {cut:.0%}</div></div>",
        unsafe_allow_html=True,
    )
    st.caption(f"Оценка по {len(probs)} одноминутным окнам (первые {len(probs)} мин записи).")
    if truth != "не указано":
        ok = (p_main >= cut) == (truth == "патология")
        st.info(f"Известное заключение: **{truth}** - модель {'права ✅' if ok else 'ошиблась ❌'}")
    st.caption(f"Запись: {prep.duration_s / 60:.1f} мин, {prep.sfreq_original:g} Гц, "
               f"{len(prep.report.original)} каналов в файле.")
with right:
    if len(probs) > 1:
        fig, ax = plt.subplots(figsize=(8, 2.6))
        ax.bar(np.arange(len(probs)), probs * 100, color=[verdict(p, cut)[1] for p in probs], width=0.8)
        ax.axhline(cut * 100, color="grey", ls="--", lw=1)
        ax.set_ylim(0, 100)
        ax.set_xlabel("минута записи")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.set_ylabel("P(патология), %")
        ax.set_title("Оценка каждого одноминутного окна (итог - их среднее)", fontsize=10)
        st.pyplot(fig, clear_figure=True)
        win_idx = st.slider("Минута для подробного просмотра", 0, len(probs) - 1, int(np.argmax(probs)))
    else:
        win_idx = 0

# ----------------------------------------------------------------- объяснение
if explain:
    with st.spinner("Расчёт карты значимости (интегрированные градиенты)..."):
        per_ch, heat = explain_window(fhash, X[win_idx], int(age), sex, win_idx)

    st.markdown(f"### Где модель нашла признаки патологии - минута {win_idx} (P = {probs[win_idx]:.0%})")
    st.caption("Цветной фон показывает, насколько каждый электрод и каждый 2-секундный отрезок сдвигали "
               "решение в сторону «патология» (метод интегрированных градиентов). Это то, на что опиралась "
               "сеть, а **не** клиническая локализация очага или заболевания.")
    sig = prep.windows[win_idx] * 1e6  # мкВ
    t = np.arange(sig.shape[1]) / core.SFREQ
    step = 4
    spacing = np.percentile(np.abs(sig), 99) * 1.2 + 1e-9
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.imshow(heat, aspect="auto", cmap="Reds", alpha=0.55, vmin=0, vmax=1,
              extent=[0, heat.shape[1] * 2.0, 21 - 0.5, -0.5])
    for i in range(21):
        ax.plot(t[::step], i - np.clip(sig[i, ::step] / spacing, -0.6, 0.6), lw=0.5, color="#1b2631")
    ax.set_yticks(range(21))
    ax.set_yticklabels(core.ELECTRODES)
    ax.set_xlim(0, 60)
    ax.set_ylim(21 - 0.5, -0.5)
    ax.set_xlabel("секунды")
    ax.set_title(f"ЭЭГ, минута {win_idx} (усреднённый референт, 0,5-40 Гц) с картой значимости", fontsize=11)
    st.pyplot(fig, clear_figure=True)

    c1, c2 = st.columns(2)
    with c1:
        order = np.argsort(per_ch)[::-1]
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.barh([core.ELECTRODES[i] for i in order][::-1], (per_ch[order] * 100)[::-1], color="#c0392b")
        ax.set_xlabel("% признаков «патологии»")
        ax.set_title("Вклад электродов", fontsize=10)
        st.pyplot(fig, clear_figure=True)
    with c2:
        top = order[:3]
        seg = np.argsort(heat.sum(axis=0))[::-1][:3]
        left_side = {"FP1", "F3", "F7", "C3", "T3", "T5", "P3", "O1", "A1"}
        right_side = {"FP2", "F4", "F8", "C4", "T4", "T6", "P4", "O2", "A2"}
        lsum = sum(per_ch[i] for i, e in enumerate(core.ELECTRODES) if e in left_side)
        rsum = sum(per_ch[i] for i, e in enumerate(core.ELECTRODES) if e in right_side)
        st.markdown("**Кратко**")
        st.markdown(
            "- Наиболее значимые электроды: "
            + ", ".join(f"**{core.ELECTRODES[i]}** ({per_ch[i]:.0%})" for i in top)
            + "\n- Наиболее значимые отрезки: " + ", ".join(f"{s * 2}-{s * 2 + 2} с" for s in sorted(seg))
            + f"\n- Распределение по полушариям: левое **{lsum:.0%}**, правое **{rsum:.0%}**, "
              f"средняя линия **{1 - lsum - rsum:.0%}**")

with st.expander("Использованное соответствие каналов"):
    st.write({e: prep.report.mapping.get(e, "отсутствует -> нули") for e in core.ELECTRODES})
