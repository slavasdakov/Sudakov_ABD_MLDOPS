import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

st.set_page_config(page_title="Inference Analysis", layout="wide")
st.title("Анализ результатов инференса")

PRED_COL = "prediction"


def load_csv(uploaded, name: str) -> pd.DataFrame:
    df = pd.read_csv(uploaded)
    if PRED_COL not in df.columns:
        st.error(f"{name}: нет колонки '{PRED_COL}'")
        st.stop()
    return df


def stats(df: pd.DataFrame) -> dict:
    s = df[PRED_COL]
    return {
        "n": len(df),
        "mean": float(s.mean()),
        "median": float(s.median()),
        "std": float(s.std()),
        "min": float(s.min()),
        "max": float(s.max()),
    }


col1, col2 = st.columns(2)
with col1:
    base_file = st.file_uploader("Базовая выборка (CSV)", type="csv", key="base")
with col2:
    new_file = st.file_uploader("Новая выборка (CSV)", type="csv", key="new")

if not base_file:
    st.info("Загрузи хотя бы базовую выборку с колонкой 'prediction'.")
    st.stop()

base = load_csv(base_file, "Базовая")
new = load_csv(new_file, "Новая") if new_file else None


st.subheader("Статистики")
m1, m2 = st.columns(2)
m1.metric("Базовая: объектов", stats(base)["n"])
if new is not None:
    m2.metric("Новая: объектов", stats(new)["n"])

stats_table = pd.DataFrame({"Базовая": stats(base)})
if new is not None:
    stats_table["Новая"] = pd.Series(stats(new))
st.dataframe(stats_table)

#  визуализация 1: гистограмма распределения 
st.subheader("Распределение предсказаний")
hist_data = base[[PRED_COL]].assign(dataset="Базовая")
if new is not None:
    hist_data = pd.concat([hist_data, new[[PRED_COL]].assign(dataset="Новая")])

hist = (
    alt.Chart(hist_data)
    .mark_bar(opacity=0.6)
    .encode(
        x=alt.X(f"{PRED_COL}:Q", bin=alt.Bin(maxbins=40), title="Предсказание"),
        y=alt.Y("count():Q", title="Количество"),
        color="dataset:N",
    )
    .properties(height=350)
)
st.altair_chart(hist, use_container_width=True)

# визуализация 2: boxplot + сравнение 
if new is not None:
    st.subheader("Сравнение: базовая vs новая")
    box_data = pd.concat([
        base[[PRED_COL]].assign(dataset="Базовая"),
        new[[PRED_COL]].assign(dataset="Новая"),
    ])
    box = (
        alt.Chart(box_data)
        .mark_boxplot()
        .encode(
            x=alt.X("dataset:N", title="Выборка"),
            y=alt.Y(f"{PRED_COL}:Q", title="Предсказание"),
            color="dataset:N",
        )
        .properties(height=350)
    )
    st.altair_chart(box, use_container_width=True)

    st.subheader("Различия")
    b, n = base[PRED_COL], new[PRED_COL]
    st.write({
        "дельта среднего (new - base)": float(n.mean() - b.mean()),
        "дельта медианы (new - base)":  float(n.median() - b.median()),
    })
else:
    st.info("Загрузи новую выборку, чтобы увидеть сравнение.")