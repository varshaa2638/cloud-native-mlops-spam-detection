from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

ORIGINAL_PATH = "data/spam.csv"
INCOMING_PATH = "data/incoming.csv"
MODEL_PATH = "model.joblib"
ALPHA = 1.0


def load_data():
    original = pd.read_csv(ORIGINAL_PATH, sep="\t", names=["label", "message"])
    frames = [original]
    n_new = 0

    if Path(INCOMING_PATH).exists():
        incoming = pd.read_csv(INCOMING_PATH)[["label", "message"]].dropna()
        incoming = incoming[incoming["label"].isin(["ham", "spam"])]
        incoming = incoming.drop_duplicates(subset="message")
        n_new = len(incoming)
        frames.append(incoming)

    df = pd.concat(frames, ignore_index=True)
    df["label"] = df["label"].map({"ham": 0, "spam": 1})
    return df, n_new


def main():
    df, n_new = load_data()
    print(f"Training data: {len(df)} messages ({n_new} new)")

    X_train, X_test, y_train, y_test = train_test_split(
        df["message"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    # score the current model on the same test set
    old_model = joblib.load(MODEL_PATH)
    old_preds = old_model.predict(X_test)
    old_acc = accuracy_score(y_test, old_preds)
    old_f1 = f1_score(y_test, old_preds)

    # train the new model
    new_model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("nb", MultinomialNB(alpha=ALPHA)),
    ])
    new_model.fit(X_train, y_train)
    new_preds = new_model.predict(X_test)
    new_acc = accuracy_score(y_test, new_preds)
    new_f1 = f1_score(y_test, new_preds)

    mlflow.set_experiment("spam-detection")
    with mlflow.start_run(run_name="retrain"):
        mlflow.log_param("alpha", ALPHA)
        mlflow.log_param("source", "retrain")
        mlflow.log_param("new_messages", n_new)
        mlflow.log_metric("accuracy", new_acc)
        mlflow.log_metric("f1", new_f1)
        mlflow.log_metric("old_model_accuracy", old_acc)
        mlflow.sklearn.log_model(new_model, "model")

    print(f"Old model: accuracy={old_acc:.4f} f1={old_f1:.4f}")
    print(f"New model: accuracy={new_acc:.4f} f1={new_f1:.4f}")

    if new_acc >= old_acc:
        joblib.dump(new_model, MODEL_PATH)
        print("New model is not worse. model.joblib updated.")
    else:
        print("New model is worse. Keeping the old model.joblib.")


if __name__ == "__main__":
    main()