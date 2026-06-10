import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.metrics import confusion_matrix

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(BASE_DIR, "data", "synthetic_dog_breed_health_data.csv")
MODEL_PATH = os.path.join(BASE_DIR, "data", "model_weights.mw")

st.title("Анализ здоровья собак 🐶")

# загрузка
@st.cache_data
def load():
    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=["ID", "Synthetic"], errors="ignore")
    return df

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

df = load()
bundle = load_model()
model = bundle["model"]
encoders = bundle["encoders"]
cat_cols = bundle["cat_cols"]
num_cols = bundle["num_cols"]
imp = bundle["importances"]

# контрол 1: фильтр по породе 
breeds = ["Все"] + sorted(df["Breed"].dropna().unique().tolist())
breed = st.selectbox("Порода", breeds)

df_view = df if breed == "Все" else df[df["Breed"] == breed]
st.write(f"Записей: {len(df_view)} | Здоровых: {(df_view['Healthy']=='Yes').sum()} | Нездоровых: {(df_view['Healthy']=='No').sum()}")

st.markdown("---")

# распределение классов
st.subheader("Распределение классов")
fig, ax = plt.subplots()
counts = df_view["Healthy"].value_counts()
ax.bar(counts.index, counts.values, color=["tomato", "steelblue"])
ax.set_ylabel("Количество")
ax.set_xlabel("Здорова ли собака")
st.pyplot(fig)

st.markdown("---")

# # контрол 2: выбор признака для гистограммы
# st.subheader("Анализ признака")
# feat = st.selectbox("Числовой признак", num_cols)

# fig2, axes = plt.subplots(1, 2, figsize=(10, 3))
# for i, cls in enumerate(["No", "Yes"]):
#     vals = df_view[df_view["Healthy"] == cls][feat].dropna()
#     axes[i].hist(vals, bins=20, color=["tomato", "steelblue"][i], edgecolor="white")
#     axes[i].set_title(f"{'Нездоровые' if cls=='No' else 'Здоровые'} — {feat}")
#     axes[i].axvline(vals.mean(), color="black", linestyle="--", label=f"среднее {vals.mean():.1f}")
#     axes[i].legend(fontsize=8)
# st.pyplot(fig2)

# st.markdown("---")

# топ признаков
st.subheader("Важность признаков (RandomForest)")
fig3, ax3 = plt.subplots(figsize=(8, 4))
imp.head(10)[::-1].plot(kind="barh", ax=ax3, color="steelblue")
ax3.set_xlabel("Важность")
st.pyplot(fig3)

# st.markdown("---")

# col1, col2 = st.columns(2)
with st.sidebar:
    # прогноз
    st.subheader("Прогноз здоровья собаки")
    st.write("Заполни параметры — модель скажет, здоров ли Ваш питомец.")
    breed_p = st.selectbox("Порода", sorted(df["Breed"].dropna().unique()))
    sex = st.selectbox("Пол", ["Male", "Female"])
    neuter = st.selectbox("Стерилизация", ["Neutered", "Spayed", "Unknown"])
    activity = st.selectbox("Активность собаки", ["Active", "Low", "Moderate", "Very Active"])
    diet = st.selectbox("Тип питания", ["Wet food", "Home cooked", "Hard food", "Special diet"])
    meds = st.selectbox("Принимает лекарства?", ["No", "Yes"])
    seizures = st.selectbox("Были судороги?", ["No", "Yes"])

    # контрол 3 — числовые слайдеры
    age = st.slider("Возраст (лет)", 1, 13, 5)
    weight = st.slider("Вес (lbs)", 5, 120, 40)
    walk = st.slider("Прогулки в день (мили)", 0.0, 10.0, 2.0, 0.5)
    sleep = st.slider("Часов сна", 6, 16, 11)
    playtime = st.slider("Время игры (час/день)", 0.0, 5.0, 1.0, 0.5)
    vet = st.slider("Визитов к ветеринару в год", 0, 4, 1)
    # контрол 4 — числовой input
    temp = st.number_input("Средняя температура (°F)", 30, 100, 65)

    if st.button("Определить"):
        row = {
            "Breed": breed_p, "Breed Size": "Unknown", "Sex": sex,
            "Spay/Neuter Status": neuter, "Daily Activity Level": activity,
            "Diet": diet, "Food Brand": "Unknown",
            "Other Pets in Household": "Unknown",
            "Medications": meds, "Seizures": seizures,
            "Owner Activity Level": "Unknown",
            "Age": age, "Weight (lbs)": weight,
            "Daily Walk Distance (miles)": walk,
            "Hours of Sleep": sleep, "Play Time (hrs)": playtime,
            "Annual Vet Visits": vet, "Average Temperature (F)": temp,
        }
        inp = pd.DataFrame([row])

        for c in cat_cols:
            inp[c] = inp[c].fillna("Unknown").astype(str)
            le = encoders[c]
            inp[c] = inp[c].apply(lambda x: le.transform([x])[0] if x in le.classes_ else -1)
        for c in num_cols:
            inp[c] = inp[c].fillna(encoders.get(f"median_{c}", 0))

        pred = model.predict(inp[cat_cols + num_cols])[0]
        prob = model.predict_proba(inp[cat_cols + num_cols])[0]

        if pred == 1:
            st.success(f"Питомец здоров — вероятность {prob[1]:.1%}")
        else:
            st.error(f"Питомец болен — вероятность {prob[0]:.1%}")
