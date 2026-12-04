import sys
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score

# alpha comes from the command line, default 1.0
alpha = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0

# load data: tab-separated, no header
df = pd.read_csv("data/spam.csv", sep="\t", names=["label", "message"])
df["label"] = df["label"].map({"ham": 0, "spam": 1})

# 80/20 split
X_train, X_test, y_train, y_test = train_test_split(
    df["message"], df["label"], test_size=0.2, random_state=42
)

# pipeline: text -> TF-IDF numbers -> Naive Bayes classifier
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("nb", MultinomialNB(alpha=alpha)),
])

mlflow.set_experiment("spam-detection")
with mlflow.start_run():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    print(f"alpha={alpha}  accuracy={acc:.4f}  f1={f1:.4f}")

    mlflow.log_param("alpha", alpha)
    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("f1", f1)
    mlflow.sklearn.log_model(model, "model")

    joblib.dump(model, "model.joblib")