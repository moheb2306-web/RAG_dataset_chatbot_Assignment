"""Load and clean the college FAQ CSV dataset."""
from pathlib import Path
import pandas as pd


def load_dataset(file_path: str | Path) -> pd.DataFrame:
    """Read the FAQ CSV and remove unusable or duplicate rows."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    data = pd.read_csv(path)
    required_columns = {"question", "answer"}
    if not required_columns.issubset(data.columns):
        raise ValueError("Dataset must contain 'question' and 'answer' columns.")

    data = data[["question", "answer"]].copy()
    data["question"] = data["question"].fillna("").astype(str).str.strip()
    data["answer"] = data["answer"].fillna("").astype(str).str.strip()
    data = data[(data["question"] != "") & (data["answer"] != "")]
    data = data.drop_duplicates(subset=["question", "answer"]).reset_index(drop=True)

    if data.empty:
        raise ValueError("The dataset has no usable question-and-answer records.")
    return data
