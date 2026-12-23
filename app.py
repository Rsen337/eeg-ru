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

import numpy as np
import pandas as pd
import streamlit as st
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis  # noqa: E402
import eeg_core as core  # noqa: E402
import viz  # noqa: E402

st.set_page_config(page_title="Детектор патологической ЭЭГ", page_icon="🧠", layout="wide")
# На общем сервере cpu_count() показывает ядра всей машины, а не долю приложения: лишние потоки
# тратят в несколько раз больше процессорного времени почти без ускорения.
torch.set_num_threads(min(2, os.cpu_count() or 1))
DEVICE = "cpu"
# Входит в ключи кэша: после обновления кода или данных на сервере старые объекты не используются.
VERSION = "-".join(str((HERE / f).stat().st_mtime_ns) for f in
                   ("eeg_core.py", "analysis.py", "models.py", "reference.json", "model_bundle/bundle.json"))

CUT_RU = {
    "0.50 (default)": ("Стандартный порог 50 %", "Сбалансированный режим."),
    "sensitivity ≥ 90% on validation": (
        "Скрининг: чувствительность ≥ 90 %",
        "Пропускает меньше патологических ЭЭГ, но чаще ошибочно отмечает нормальные."),
    "Youden (max sens+spec) on validation": (
        "Индекс Юдена (макс. чувствительность + специфичность)",
        "Порог, при котором сумма чувствительности и специфичности на валидации максимальна."),
}


st.markdown("""<style>
.block-container{max-width:1240px;padding-top:3rem}
.block-container h1{font-size:2.3rem;letter-spacing:-.015em}
.block-container h2{font-size:1.65rem;padding-top:1.6rem}
iframe{display:block}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def get_bundle(version: str):
    return core.ModelBundle(device=DEVICE)


@st.cache_data(max_entries=4, show_spinner=False)
def prepare(version: str, file_hash: str, _data: bytes, minutes: int):
    """Чтение и предобработка EDF (кэшируется по содержимому файла)."""
    fd, tmp = tempfile.mkstemp(suffix=".edf")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(_data)
        return core.prepare_recording(tmp, max_minutes=minutes)
    finally:
        os.remove(tmp)  # загруженный файл не хранится


@st.cache_data(max_entries=8, show_spinner=False)
def score(version: str, file_hash: str, _x: np.ndarray, age, sex):
    """Логиты 5 сетей по минутам, вклад каждого момента времени, отклики слоёв для самой значимой минуты."""
    b = get_bundle(VERSION)
    det = b.details(_x, age, sex)
    return det, b.activations(_x[int(det["per_net"].mean(0).argmax())], age, sex)


@st.cache_data(max_entries=4, show_spinner=False)
def measure(version: str, file_hash: str, _windows: np.ndarray, missing: tuple):
    return analysis.measure(_windows * 1e6, missing)


@st.cache_data
def get_reference(version: str):
    return analysis.load_reference()


@st.cache_data(max_entries=16, show_spinner=False)
def explain_window(version: str, file_hash: str, _x_one: np.ndarray, age, sex, win_idx: int):
    attr = core.saliency(get_bundle(VERSION).ensemble(age, sex), _x_one, device=DEVICE)
    return core.summarize_saliency(attr, seconds_per_bin=2.0)


def header_age_sex(data: bytes):
    head = data[:88].decode("latin-1", errors="ignore")
    m = re.search(r"Age:(\d+)", head)
    age = int(m.group(1)) if m and 0 <= int(m.group(1)) <= 110 else None
    parts = head[8:].split()
    sex = parts[1] if len(parts) > 1 and parts[1] in ("M", "F") else None
    return age, sex


bundle = get_bundle(VERSION)
ref = get_reference(VERSION)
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
    st.caption(CUT_RU.get(cut_key, ("", ""))[1] + f" Порог: {viz.pct(cut)}.")
    ce = (cfg.get("cutoff_eval_metrics") or {}).get(cut_key, cfg["eval_metrics"])
    st.subheader("Точность на тестовой выборке TUH (276 записей)")
    c1, c2 = st.columns(2)
    c1.metric("Точность", viz.pct(ce['acc'], 1))
    c2.metric("ROC AUC", viz.num(cfg['eval_metrics']['auc'], 3))
    c1.metric("Чувствительность", viz.pct(ce['sens'], 1))
    c2.metric("Специфичность", viz.pct(ce['spec'], 1))
    st.caption("Тестовая выборка не использовалась ни при обучении, ни при выборе порога.")
    st.divider()
    st.caption("⚠️ Исследовательский прототип. Не является медицинским изделием и не предназначен "
               "для постановки диагноза.")

# ----------------------------------------------------------------- ввод
st.title("Детектор патологической ЭЭГ")
st.write("Загрузите запись ЭЭГ. Программа покажет, как она её обрабатывает, оценит вероятность патологии "
         "и объяснит, на что опиралась.")

# Без type=["edf"]: iPhone и iPad не знают это расширение и делают все файлы недоступными для выбора.
# Формат проверяется ниже по содержимому.
up = st.file_uploader("Файл EDF / EDF+: референтный монтаж, 19 электродов системы 10-20, желательно A1/A2",
                      accept_multiple_files=False)
if up is None:
    st.caption("Файл обрабатывается только в памяти и не сохраняется.")
    st.markdown("""
**Что вы увидите**

- обработку вашей записи по шагам: от сырого сигнала до решения пяти нейросетей;
- вероятность патологии и сравнение с 276 проверочными записями;
- саму ЭЭГ с подсветкой мест, повлиявших на решение;
- ритмы, амплитуду и асимметрию в сравнении с нормой для возраста пациента.
""")
    st.stop()

data = up.getvalue()
if data[:8].strip() != b"0":  # так начинается любой файл EDF/EDF+
    st.error(f"Файл «{up.name}» не в формате EDF. Нужна запись ЭЭГ в формате EDF или EDF+ (обычно с расширением .edf). "
             "Если файл в архиве ZIP, сначала распакуйте его.")
    st.stop()
fhash = hashlib.sha1(data).hexdigest()

h_age, h_sex = header_age_sex(data)
c1, c2, c3 = st.columns([1, 1, 2])
age = int(c1.number_input("Возраст пациента", 0, 110, h_age if h_age is not None else 50,
                          help="Берётся из заголовка EDF, если он там есть. Модель учитывает возраст и пол."))
sex_ru = c2.selectbox("Пол", ["Ж", "М"], index=1 if h_sex == "M" else 0)
sex = "F" if sex_ru == "Ж" else "M"
truth = c3.selectbox("Известное заключение (необязательно, для проверки)", ["не указано", "норма", "патология"])
if h_age is None:
    st.caption("Возраст не найден в заголовке файла - укажите его вручную.")

# ----------------------------------------------------------------- анализ
with st.status("Анализ записи...", expanded=False) as status:
    try:
        status.update(label="Чтение файла, усреднённый референт и фильтр...")
        prep = prepare(VERSION, fhash, data, bundle.minutes)
    except core.InputError as e:
        status.update(label="Запись не подходит для анализа", state="error")
        st.error(str(e))
        st.stop()
    X = bundle.prepare(prep.windows)
    status.update(label=f"{len(bundle.members)} нейросетей оценивают {len(X)} мин записи...")
    det, acts = score(VERSION, fhash, X, age, sex)
    status.update(label="Измерение ритмов...")
    meas = measure(VERSION, fhash, prep.windows, tuple(prep.report.missing))
    if meas["artifact"] > 0.9 and meas["amp"] < 1.0:
        status.update(label="Запись не подходит для анализа", state="error")
        st.error("В записи почти нет сигнала: каналы пустые или электроды были отключены. Оценка была бы бессмысленной.")
        st.stop()
    status.update(label="Анализ завершён", state="complete")
    st.write(f"Прочитано каналов: {len(prep.report.original)}. Длительность: {viz.num(prep.duration_s / 60, 1)} мин. "
             f"Оценено минут: {len(X)}.")

win_logits = det["per_net"].mean(0)
win_p = bundle.calibrated(win_logits)
net_p = bundle.calibrated(det["per_net"])
p_main = float(bundle.calibrated(win_logits.mean()))
group = ref["groups"][analysis.age_group(age)]

for w in prep.warnings:
    st.warning(w)

# ----------------------------------------------------------------- обработка по шагам
st.header("Как обрабатывалась запись")
st.caption(f"{up.name}. Все графики построены по данным этой записи; можно остановить показ или выбрать любой шаг.")
viz.show("pipeline", viz.pipeline_data(prep, bundle, X, acts, net_p, win_p, p_main, cut, f"{fhash[:12]}-{age}{sex}"), 590)

# ----------------------------------------------------------------- результат
st.header("Результат")
viz.show("result", viz.result_data(bundle, det, net_p, win_p, p_main, cut, ref, truth), 860)

items = viz.measure_items(meas, group)
main, care = viz.explanation(p_main, cut, {"rec": bundle.calibrated(det["per_net"].mean(1))}, win_p, meas, items, prep,
                             h_age is not None, ref)
c1, c2 = st.columns(2, gap="large")
c1.markdown("#### Что это значит\n" + "\n".join(f"- {t}" for t in main))
c2.markdown("#### На что обратить внимание\n" + "\n".join(f"- {t}" for t in care))


# ----------------------------------------------------------------- просмотр ЭЭГ
@st.fragment
def eeg_section():
    st.header("Что именно увидела модель")
    n = len(win_p)
    top = int(np.argmax(win_p))
    win = top
    if n > 1:
        picked = st.segmented_control(
            "Минута записи (сначала открыта та, где оценка выше всего)", list(range(n)), default=top,
            format_func=lambda i: f"{i + 1}-я: {viz.pct(win_p[i])}", key=f"minute-{fhash[:12]}-{age}{sex}")
        win = top if picked is None else picked
    with st.spinner("Расчёт карты значимости..."):
        per_ch, heat = explain_window(VERSION, fhash, X[win], age, sex, win)
    st.caption("Оранжевым подсвечены места, сдвигавшие решение к патологии. Запись можно листать мышью или стрелками, "
               "менять усиление и монтаж. Отрицательность вверх, как принято в ЭЭГ.")
    viz.show("viewer", viz.viewer_data(prep.windows[win] * 1e6, per_ch, heat), 1010)


eeg_section()

# ----------------------------------------------------------------- измерения
st.header("Измерения ЭЭГ")
if "pct" in group:
    a0, a1 = group["age"]
    ages = f"{a0} лет и старше" if a1 > 110 else f"{a0}-{a1} лет"
    st.caption(f"Обычные показатели, посчитанные без нейросети, рядом с {group['n']} нормальными записями TUH "
               f"той же возрастной группы ({ages}). Это статистика, а не клинические нормы: выход за пределы сам по себе "
               "не означает болезнь.")
else:
    st.caption("Обычные показатели, посчитанные без нейросети. Для пациентов младше 18 лет в TUH слишком мало нормальных "
               "записей, поэтому сравнения с нормой нет.")
viz.show("measures", viz.measures_data(meas, group, ref), 1220)

# ----------------------------------------------------------------- таблицы
with st.expander("Все числа таблицей"):
    st.dataframe(pd.DataFrame([{
        "Показатель": i["name"], "Значение": f"{i['text']} {i['unit']}".strip(),
        "90 % нормальных записей": f"{i['ends'][0]}-{i['ends'][1]}" if i["p"] else "нет данных",
        "Вывод": i["verdict"] or ""} for i in items]), hide_index=True, use_container_width=True)
    tab = pd.DataFrame({f"Сеть {k + 1}": [viz.pct(v) for v in net_p[k]] for k in range(len(net_p))})
    tab.insert(0, "Минута", range(1, len(win_p) + 1))
    tab["Вместе"] = [viz.pct(v) for v in win_p]
    st.dataframe(tab, hide_index=True, use_container_width=True)
with st.expander("Соответствие каналов"):
    st.dataframe(pd.DataFrame([{"Электрод": viz.nice(e), "Канал в файле": prep.report.mapping.get(e, "нет, заменён нулями"),
                                "Пригодных отрезков": viz.pct(meas["good_frac"][i])}
                               for i, e in enumerate(core.ELECTRODES)]), hide_index=True, use_container_width=True)
