"""Dataset loading and validation helpers."""
from pathlib import Path
import pandas as pd

def load_csv(path: str | Path, *, text_column: str, target_column: str | None = None,
             nrows: int | None = None) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Download the dataset and place it at this path; "
            "see the README dataset section."
        )
    frame = pd.read_csv(path, nrows=nrows)
    required = [text_column] + ([target_column] if target_column else [])
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(
            f"Missing required column(s) {missing} in {path.name}. "
            f"Available columns: {list(frame.columns)}"
        )
    frame = frame.dropna(subset=required).copy()
    frame[text_column] = frame[text_column].astype(str)
    if target_column:
        frame[target_column] = frame[target_column].astype(str)
    if frame.empty:
        raise ValueError("No usable rows remain after removing missing required values.")
    return frame

def save_processed_csv(frame: pd.DataFrame, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    return destination
