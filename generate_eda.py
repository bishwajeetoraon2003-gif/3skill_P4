from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "customer_feedback.csv"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")

df = pd.read_csv(DATA)

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
for ax, column in zip(axes.flat, ["sentiment", "complaint_type", "priority", "channel"]):
    order = df[column].value_counts().index
    sns.countplot(data=df, y=column, order=order, ax=ax, palette="viridis")
    ax.set_title(column.replace("_", " ").title())
    ax.set_xlabel("Count")
    ax.set_ylabel("")
plt.tight_layout()
plt.savefig(REPORTS / "class_distributions.png", dpi=160)
plt.close()

pd.crosstab(df["sentiment"], df["priority"]).plot(kind="bar", stacked=True, figsize=(9, 6), colormap="Set2")
plt.title("Sentiment vs Priority")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(REPORTS / "sentiment_priority_relationship.png", dpi=160)
plt.close()

summary = {
    "shape": list(df.shape),
    "missing_values": df.isna().sum().to_dict(),
    "duplicate_rows": int(df.duplicated().sum()),
    "dtypes": {key: str(value) for key, value in df.dtypes.items()},
    "sentiment": df["sentiment"].value_counts().to_dict(),
    "complaint_type": df["complaint_type"].value_counts().to_dict(),
    "priority": df["priority"].value_counts().to_dict(),
}
pd.Series(summary, dtype="object").to_json(REPORTS / "dataset_summary.json")
