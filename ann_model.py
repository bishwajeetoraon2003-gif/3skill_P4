import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
import seaborn as sns


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "customer_feedback.csv"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    import tensorflow as tf
    from tensorflow import keras

    df = pd.read_csv(DATA)
    texts = df["feedback_text"].astype(str)
    labels = df["priority"]
    X_train_text, X_test_text, y_train_text, y_test_text = train_test_split(
        texts, labels, test_size=0.20, random_state=42, stratify=labels
    )

    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True)
    X_train = vectorizer.fit_transform(X_train_text).astype("float32").toarray()
    X_test = vectorizer.transform(X_test_text).astype("float32").toarray()
    joblib.dump(vectorizer, MODELS / "priority_tfidf_ann.pkl")

    encoder = LabelEncoder()
    y_train = encoder.fit_transform(y_train_text)
    y_test = encoder.transform(y_test_text)
    joblib.dump(encoder, MODELS / "priority_label_encoder.pkl")

    baseline = LogisticRegression(max_iter=1000, class_weight="balanced")
    baseline.fit(vectorizer.transform(X_train_text), y_train_text)
    baseline_pred = baseline.predict(vectorizer.transform(X_test_text))
    joblib.dump(baseline, MODELS / "priority_ann_baseline.pkl")

    model = keras.Sequential([
        keras.layers.Input(shape=(X_train.shape[1],)),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dropout(0.30),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dropout(0.20),
        keras.layers.Dense(len(encoder.classes_), activation="softmax"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=3, restore_best_weights=True
    )
    history = model.fit(
        X_train, y_train, validation_split=0.15, epochs=20, batch_size=64,
        callbacks=[early_stop], verbose=1,
    )
    ann_pred = encoder.inverse_transform(np.argmax(model.predict(X_test, verbose=0), axis=1))
    model.save(MODELS / "priority_ann.keras")

    labels = list(encoder.classes_)
    cm = confusion_matrix(y_test_text, ann_pred, labels=labels)
    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Purples", xticklabels=labels, yticklabels=labels)
    plt.title("Priority ANN Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(REPORTS / "priority_ann_confusion_matrix.png", dpi=160)
    plt.close()

    comparison = {
        "baseline_accuracy": accuracy_score(y_test_text, baseline_pred),
        "ann_accuracy": accuracy_score(y_test_text, ann_pred),
        "baseline_report": classification_report(y_test_text, baseline_pred, zero_division=0, output_dict=True),
        "ann_report": classification_report(y_test_text, ann_pred, zero_division=0, output_dict=True),
    }
    (REPORTS / "ann_comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    pd.DataFrame(history.history).to_csv(REPORTS / "ann_training_history.csv", index=False)
    print(json.dumps({
        "baseline_accuracy": comparison["baseline_accuracy"],
        "ann_accuracy": comparison["ann_accuracy"],
    }, indent=2))


if __name__ == "__main__":
    import os
    main()
