"""Classification metrics and report persistence."""
from pathlib import Path
import json
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, classification_report,
    confusion_matrix,
)

def evaluate_classifier(y_true, y_pred) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(precision),
        "recall_weighted": float(recall),
        "f1_weighted": float(f1),
        "classification_report": classification_report(y_true, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }

def save_evaluation(metrics: dict, output_dir: str | Path, model_name: str) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    serializable = {k: v for k, v in metrics.items() if k != "classification_report"}
    (output / f"{model_name}_metrics.json").write_text(
        json.dumps(serializable, indent=2), encoding="utf-8"
    )
    (output / f"{model_name}_classification_report.txt").write_text(
        metrics["classification_report"], encoding="utf-8"
    )
    pd.DataFrame(metrics["confusion_matrix"]).to_csv(
        output / f"{model_name}_confusion_matrix.csv", index=False
    )
