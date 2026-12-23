import sys
from pathlib import Path

import pandas as pd
from evidently import Report, Dataset, DataDefinition
from evidently.presets import DataDriftPreset

REFERENCE_PATH = "data/spam.csv"
INCOMING_PATH = "data/incoming.csv"
REPORT_PATH = "reports/drift_report.html"
DRIFT_SHARE_THRESHOLD = 0.5   # drift if at least half of the features drift
MIN_ROWS = 30                 # too little new data to judge
FEATURES = ["length", "word_count", "digit_count", "special_count"]


def make_features(messages: pd.Series) -> pd.DataFrame:
    messages = messages.astype(str)
    return pd.DataFrame({
        "length": messages.str.len(),
        "word_count": messages.str.split().str.len(),
        "digit_count": messages.str.count(r"\d"),
        "special_count": messages.str.count(r"[^A-Za-z0-9\s]"),
    })


def main() -> int:
    if not Path(INCOMING_PATH).exists():
        print("No incoming.csv found, nothing to compare.")
        return 0

    reference_raw = pd.read_csv(REFERENCE_PATH, sep="\t", names=["label", "message"])
    incoming_raw = pd.read_csv(INCOMING_PATH).dropna(subset=["message"])

    if len(incoming_raw) < MIN_ROWS:
        print(f"Only {len(incoming_raw)} new messages (need {MIN_ROWS}). No drift check.")
        return 0

    reference = make_features(reference_raw["message"])
    current = make_features(incoming_raw["message"])

    schema = DataDefinition(numerical_columns=FEATURES)
    report = Report([DataDriftPreset()])
    result = report.run(
        reference_data=Dataset.from_pandas(reference, data_definition=schema),
        current_data=Dataset.from_pandas(current, data_definition=schema),
    )

    Path("reports").mkdir(exist_ok=True)
    result.save_html(REPORT_PATH)

    # share of features that drifted (0.0 to 1.0)
    metrics = result.dict()["metrics"]
    share = next(
        m["value"]["share"]
        for m in metrics
        if m["metric_name"].startswith("DriftedColumnsCount")
    )

    print(f"Share of drifted features: {share:.2f} (threshold {DRIFT_SHARE_THRESHOLD})")
    print(f"Report saved to {REPORT_PATH}")

    if share >= DRIFT_SHARE_THRESHOLD:
        print("DRIFT DETECTED")
        return 10
    print("No drift")
    return 0


if __name__ == "__main__":
    sys.exit(main())