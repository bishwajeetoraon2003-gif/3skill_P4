from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "customer_feedback.csv"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
MODELS.mkdir(exist_ok=True)
REPORTS.mkdir(exist_ok=True)


def evaluate(name, model, X_test, y_test):
    predictions = model.predict(X_test)
    report = classification_report(y_test, predictions, zero_division=0, output_dict=True)
    (REPORTS / f"{name}_classification_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    labels = sorted(set(y_test) | set(predictions))
    cm = confusion_matrix(y_test, predictions, labels=labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title(f"{name.replace('_', ' ').title()} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(REPORTS / f"{name}_confusion_matrix.png", dpi=160)
    plt.close()
    return {
        "accuracy": accuracy_score(y_test, predictions),
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"],
    }


def main():
    df = pd.read_csv(DATA)
    df = df.drop_duplicates().dropna(subset=["feedback_text", "sentiment", "complaint_type", "priority"])
    df["feedback_text"] = df["feedback_text"].astype(str).str.strip()

    X = df["feedback_text"]
    results = {}

    for target, model in [
        ("sentiment", LinearSVC()),
        ("complaint_type", LinearSVC()),
    ]:
        X_train, X_test, y_train, y_test = train_test_split(
            X, df[target], test_size=0.20, random_state=42, stratify=df[target]
        )
        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2),
                                      sublinear_tf=True, max_features=20000)),
            ("classifier", model),
        ])
        pipeline.fit(X_train, y_train)
        results[target] = evaluate(target, pipeline, X_test, y_test)
        joblib.dump(pipeline, MODELS / f"{target}_pipeline.pkl")

    X_train, X_test, y_train, y_test = train_test_split(
        X, df["priority"], test_size=0.20, random_state=42, stratify=df["priority"]
    )
    priority_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2),
                                  sublinear_tf=True, max_features=20000)),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    grid = GridSearchCV(
        priority_pipeline,
        {"classifier__C": [0.25, 1.0, 4.0], "tfidf__min_df": [1, 2]},
        cv=3, scoring="f1_macro", n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    priority_pipeline = grid.best_estimator_
    results["priority"] = evaluate("priority", priority_pipeline, X_test, y_test)
    results["priority"]["best_params"] = grid.best_params_
    results["priority"]["best_cv_f1_macro"] = grid.best_score_
    joblib.dump(priority_pipeline, MODELS / "priority_pipeline.pkl")

    (REPORTS / "model_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
