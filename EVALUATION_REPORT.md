# Evaluation Report

## Dataset

The project uses 30,000 customer feedback records with no missing values or duplicate rows.

## Traditional Machine Learning Models

| Task | Model | Test Accuracy | Macro F1 | Weighted F1 |
|---|---|---:|---:|---:|
| Sentiment | TF-IDF + LinearSVC | 1.0000 | 1.0000 | 1.0000 |
| Complaint type | TF-IDF + LinearSVC | 1.0000 | 1.0000 | 1.0000 |
| Priority | TF-IDF + tuned Logistic Regression | 0.4738 | 0.4526 | 0.4535 |

GridSearchCV selected `C=0.25` and `min_df=1` for the priority model using 3-fold cross-validation.

## ANN Comparison

| Priority Model | Test Accuracy |
|---|---:|
| Logistic Regression baseline | 0.4775 |
| Keras feed-forward ANN | 0.4827 |

The ANN provided a small improvement over the traditional baseline. Its architecture is 5000 TF-IDF inputs, Dense 128 with ReLU, dropout, Dense 64 with ReLU, dropout, and Dense 3 with softmax.

## Observations

- Sentiment and complaint classification are highly separable in this synthetic dataset.
- Priority is more difficult and remains close to baseline performance.
- Text should not be the only source for priority; structured fields such as order value, customer type, or channel could improve it.
- The final Streamlit application uses the ANN for priority while retaining the tuned traditional priority pipeline as a saved baseline.
