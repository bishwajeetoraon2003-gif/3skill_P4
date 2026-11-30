# AI-Powered Customer Feedback Analyzer

## Problem

This application predicts three outputs from the same customer-feedback record:

- **Sentiment:** Positive, Neutral, or Negative
- **Complaint type:** one of eight feedback categories
- **Priority:** Low, Medium, or High

## Dataset

The provided 30,000-record CSV is stored in `data/customer_feedback.csv`. Each record has feedback text and the sentiment, complaint, priority, channel, customer type, order value, and customer tenure fields.

## Project Structure

```text
customer-feedback-analyzer/
├── data/customer_feedback.csv
├── notebooks/
├── models/
├── reports/
├── app.py
├── train_models.py
├── ann_model.py
├── generate_eda.py
├── requirements.txt
└── README.md
```

## Workflow

1. Inspect, clean, and split the dataset.
2. Explore class distributions and relationships.
3. Convert feedback text to TF-IDF features.
4. Train LinearSVC models for sentiment and complaint type.
5. Tune Logistic Regression with GridSearchCV for priority.
6. Train a Keras feed-forward ANN for priority and compare it with a traditional baseline.
7. Evaluate with accuracy, precision, recall, F1, and confusion matrices.
8. Save pipelines and ANN artifacts for inference.
9. Serve the complete result through Streamlit.

## Setup

Create an ARM-compatible environment on Apple Silicon:

```bash
conda create -n cfa python=3.11 pandas scikit-learn matplotlib seaborn streamlit tensorflow-cpu joblib jupyter -c conda-forge
conda activate cfa
python generate_eda.py
python train_models.py
python ann_model.py
streamlit run app.py
```

Open the local URL printed by Streamlit.

## Evaluation

Generated files:

- `reports/model_results.json`
- `reports/*_confusion_matrix.png`
- `reports/*_classification_report.json`
- `reports/ann_comparison.json`
- `reports/ann_training_history.csv`
- `reports/class_distributions.png`
- `reports/sentiment_priority_relationship.png`

## Conceptual Summary

TF-IDF converts text to weighted word/n-gram features and gives more important distinctive terms higher values. Logistic Regression and LinearSVC provide traditional sparse-text baselines. GridSearchCV tunes priority model parameters using cross-validation. The ANN uses dense layers with ReLU hidden activations and a softmax output; Adam updates weights using backpropagation and sparse categorical cross-entropy. The application loads the serialized pipelines and ANN artifacts, so it performs inference without retraining.
