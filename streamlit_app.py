import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.ticker import LogLocator, ScalarFormatter

from train import categorical, numeric, split_data


@st.cache_resource
def load_model(modified):
    with open("model.pkl", "rb") as file:
        return pickle.load(file)


@st.cache_data
def reference(model_time, data_time):
    data = pd.read_csv("data/listings.csv", parse_dates=["snapshot_date"])
    _, test, _, _ = split_data(data)
    return load_model(model_time).predict(test)


st.set_page_config(page_title="Стоимость аренды", layout="wide")
st.title("Прогноз стоимости аренды")
st.write("Загрузите объявления Inside Airbnb и сравните прогнозы с тестовой выборкой.")
st.caption("CSV в кодировке UTF-8 с разделителем запятой. Нужны признаки модели или готовая колонка prediction.")
st.html("""
<style>
[data-testid="stFileUploaderDropzone"] button[kind="secondary"] > div {display:none}
[data-testid="stFileUploaderDropzone"] button[kind="secondary"]::after {content:"Выбрать CSV"}
[data-testid="stFileUploaderDropzoneInstructions"] span {display:none}
[data-testid="stFileUploaderDropzoneInstructions"]::after {content:"До 200 МБ"}
</style>
""")
upload = st.file_uploader("Загрузить CSV", type="csv", label_visibility="collapsed")
if upload is None:
    st.stop()

try:
    df = pd.read_csv(upload)
except ValueError:
    st.error("Не удалось прочитать CSV. Проверьте кодировку, разделители и содержимое файла.")
    st.stop()
if df.empty:
    st.error("В файле нет строк с данными.")
    st.stop()

with st.expander("Предпросмотр данных"):
    st.dataframe(df.head(), hide_index=True)

features = numeric + categorical
missing = [col for col in features if col not in df]
if "prediction" not in df and missing:
    st.error("Отсутствуют столбцы: " + ", ".join(missing))
    st.stop()

if not Path("model.pkl").is_file() or not Path("data/listings.csv").is_file():
    st.error("Для сравнения подготовьте model.pkl и data/listings.csv по инструкции в README.")
    st.stop()

model_time = Path("model.pkl").stat().st_mtime_ns
try:
    if "prediction" in df:
        st.caption("Используются готовые прогнозы из столбца prediction.")
        df["prediction"] = pd.to_numeric(df["prediction"])
    else:
        df["prediction"] = load_model(model_time).predict(df[features])
    new = df["prediction"].to_numpy()
    if not np.isfinite(new).all() or (new <= 0).any():
        raise ValueError
except (ValueError, TypeError, OverflowError):
    st.error("Проверьте числовые признаки. Готовые прогнозы должны быть положительными числами без пропусков.")
    st.stop()

base = reference(model_time, Path("data/listings.csv").stat().st_mtime_ns)
samples = {"Эталон": base, "Новые данные": new}
colors = ["#355C91", "#C45124"]
st.subheader("Сравнение прогнозов")
stats = pd.DataFrame(samples.items(), columns=["Выборка", "Цены"])
stats["Объектов"] = stats["Цены"].map(len)
for label, func in [("Минимум", np.min), ("Медиана", np.median), ("Среднее", np.mean), ("Максимум", np.max)]:
    stats[label] = stats["Цены"].map(func).round(2)
st.dataframe(stats.drop(columns="Цены"), hide_index=True)

st.caption("Цены указаны в единицах исходного датасета. На обоих графиках шкала цен логарифмическая.")
low, high = min(base.min(), new.min()), max(base.max(), new.max())
bins = np.geomspace(low, high, 33)
left, right = st.columns(2)
hist, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
for (label, values), color in zip(samples.items(), colors):
    ax.hist(values, bins=bins, weights=np.full(len(values), 100 / len(values)),
            histtype="step", linewidth=2, label=label, color=color)
ax.set(title="Распределение прогнозов", ylabel="Доля объявлений, %")
ax.legend(frameon=False)


fig, box = plt.subplots(figsize=(7, 3.6), layout="constrained")
for i, (values, color) in enumerate(zip(samples.values(), colors)):
    box.boxplot(values, positions=[i], orientation="horizontal", widths=0.45,
                patch_artist=True, boxprops={"facecolor": color},
                medianprops={"color": "white", "linewidth": 2},
                flierprops={"markersize": 3, "markeredgecolor": color, "alpha": 0.4})
box.set_yticks([0, 1], labels=list(samples))
box.invert_yaxis()
box.set_title("Медиана и разброс цен")
for area, chart, axis in [(left, hist, ax), (right, fig, box)]:
    axis.set(xscale="log", xlim=(low * 0.9, high * 1.1), xlabel="Прогноз цены")
    axis.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    axis.xaxis.set_major_formatter(ScalarFormatter())
    axis.grid(axis="x", alpha=0.2)
    area.pyplot(chart)
    plt.close(chart)

st.subheader("Результаты")
result = df[["prediction"] + [col for col in df if col != "prediction"]]
st.dataframe(result, hide_index=True, column_config={
    "prediction": st.column_config.NumberColumn("Прогноз цены", format="%.2f")
})
st.download_button("Скачать прогнозы в CSV", result.to_csv(index=False).encode("utf-8-sig"),
                   "predictions.csv", "text/csv", on_click="ignore")
