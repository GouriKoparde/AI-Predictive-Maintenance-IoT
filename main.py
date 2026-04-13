# =========================================
# AI-Powered Predictive Maintenance System
# =========================================

# IMPORT LIBRARIES
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

import joblib
import os

# =========================================
# STEP 1: GENERATE VIRTUAL IoT DATASET
# =========================================

def generate_data(n=1000):
    np.random.seed(42)

    data = pd.DataFrame({
        "temperature": np.random.normal(70, 10, n),
        "vibration": np.random.normal(50, 15, n),
        "pressure": np.random.normal(30, 5, n),
        "runtime": np.random.randint(0, 300, n)
    })

    # Failure logic (simulate real-world condition)
    data["failure"] = (
        (data["temperature"] > 85) |
        (data["vibration"] > 80) |
        (data["pressure"] > 40) |
        (data["runtime"] > 250)
    ).astype(int)

    return data


# =========================================
# STEP 2: PREPROCESS DATA
# =========================================

def preprocess_data(df):
    print("\n🔹 Checking missing values...")
    print(df.isnull().sum())

    df = df.dropna()
    return df


# =========================================
# STEP 3: FEATURE & TARGET SPLIT
# =========================================

def split_data(df):
    X = df.drop("failure", axis=1)
    y = df["failure"]

    return train_test_split(X, y, test_size=0.2, random_state=42)


# =========================================
# STEP 4: TRAIN MODEL
# =========================================

def train_model(X_train, y_train):
    print("\n🔹 Training model...")

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    return model


# =========================================
# STEP 5: EVALUATE MODEL
# =========================================

def evaluate_model(model, X_test, y_test):
    print("\n🔹 Evaluating model...")

    y_pred = model.predict(X_test)

    print("\n✅ Accuracy:", accuracy_score(y_test, y_pred))
    print("\n📊 Classification Report:\n", classification_report(y_test, y_pred))

    return y_pred


# =========================================
# STEP 6: SAVE MODEL
# =========================================

def save_model(model):
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/model.pkl")
    print("\n💾 Model saved in models/model.pkl")


# =========================================
# STEP 7: VISUALIZATION
# =========================================

def visualize(df, y_test, y_pred):
    os.makedirs("images", exist_ok=True)

    # 1. Failure Distribution
    plt.figure()
    sns.countplot(x=df["failure"])
    plt.title("Failure Distribution")
    plt.savefig("images/failure_distribution.png")
    plt.close()

    # 2. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure()
    sns.heatmap(cm, annot=True, fmt="d")
    plt.title("Confusion Matrix")
    plt.savefig("images/confusion_matrix.png")
    plt.close()

    print("\n📊 Graphs saved in images/")


# =========================================
# STEP 8: PREDICT NEW DATA
# =========================================

def predict_new(model):
    print("\n🔮 Predicting new machine condition...")

    sample = pd.DataFrame({
        "temperature": [90],
        "vibration": [85],
        "pressure": [42],
        "runtime": [260]
    })

    prediction = model.predict(sample)

    if prediction[0] == 1:
        print("⚠️ ALERT: Machine likely to FAIL!")
    else:
        print("✅ Machine is operating normally.")


# =========================================
# MAIN FUNCTION
# =========================================

def main():
    print("🚀 Starting Predictive Maintenance System...\n")

    # Generate data
    df = generate_data(1000)

    # Save dataset
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/machine_data.csv", index=False)

    print("📁 Dataset saved in data/machine_data.csv")

    # Preprocess
    df = preprocess_data(df)

    # Split
    X_train, X_test, y_train, y_test = split_data(df)

    # Train
    model = train_model(X_train, y_train)

    # Evaluate
    y_pred = evaluate_model(model, X_test, y_test)

    # Save model
    save_model(model)

    # Visualize
    visualize(df, y_test, y_pred)

    # Predict new case
    predict_new(model)

    print("\n🎉 Project Completed Successfully!")


# RUN
if __name__ == "__main__":
    main()