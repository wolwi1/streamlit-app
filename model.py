"""
model.py — обучение RandomForest и сохранение весов в data/model_weights.mw
Запуск: python model.py
"""

import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import joblib

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(BASE_DIR, "data", "synthetic_dog_breed_health_data.csv")
MODEL_PATH = os.path.join(BASE_DIR, "data", "model_weights.mw")

CAT_COLS = [
    "Breed", "Breed Size", "Sex", "Spay/Neuter Status",
    "Daily Activity Level", "Diet", "Food Brand",
    "Other Pets in Household", "Medications", "Seizures", "Owner Activity Level",
]
NUM_COLS = [
    "Age", "Weight (lbs)", "Daily Walk Distance (miles)",
    "Hours of Sleep", "Play Time (hrs)", "Annual Vet Visits",
    "Average Temperature (F)",
]


def preprocess(df: pd.DataFrame, encoders: dict = None, fit: bool = True):
    df = df.copy()
    df = df.drop(columns=["ID", "Synthetic"], errors="ignore")
    df = df.dropna(subset=["Healthy"])
    df["Healthy"] = (df["Healthy"] == "Yes").astype(int)

    if encoders is None:
        encoders = {}

    for c in CAT_COLS:
        df[c] = df[c].fillna("Unknown").astype(str)
        if fit:
            le = LabelEncoder()
            df[c] = le.fit_transform(df[c])
            encoders[c] = le
        else:
            le = encoders[c]
            df[c] = df[c].apply(lambda x: le.transform([x])[0]
                                if x in le.classes_ else -1)

    for c in NUM_COLS:
        if fit:
            median = df[c].median()
            encoders[f"median_{c}"] = median
        else:
            median = encoders.get(f"median_{c}", 0)
        df[c] = df[c].fillna(median)

    return df, encoders


print("Загрузка данных...")
raw = pd.read_csv(DATA_PATH)
df, encoders = preprocess(raw, fit=True)

X = df[CAT_COLS + NUM_COLS]
y = df["Healthy"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Обучение RandomForest (n=200)...")
model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

pred  = model.predict(X_test)
acc   = accuracy_score(y_test, pred)
print(f"\nAccuracy на тесте: {acc:.4f}")
print(classification_report(y_test, pred, target_names=["Нездоров", "Здоров"]))

imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
print("Топ-10 признаков:")
print(imp.head(10))

os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
joblib.dump({
    "model":    model,
    "encoders": encoders,
    "cat_cols": CAT_COLS,
    "num_cols": NUM_COLS,
    "importances": imp,
}, MODEL_PATH)
print(f"\nВеса сохранены → {MODEL_PATH}")
