"""Read-only Phase 0 checks. Run from any directory with Python 3.11."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
LABELS = {"functional", "functional needs repair", "non functional"}


def discover():
    files = {}
    for folder in (ROOT, ROOT / "data/raw"):
        for path in folder.glob("*.csv"):
            columns = set(pd.read_csv(path, nrows=0).columns)
            if {"id", "status_group"} <= columns:
                role = "targets"
            elif {"id", "waterpoint_type", "date_recorded"} <= columns:
                role = "features"
            else:
                continue
            if role in files:
                raise ValueError(f"Multiple {role} files: {files[role]} and {path}")
            files[role] = path
    if len(files) != 2:
        raise FileNotFoundError("Expected features and targets in project root or data/raw")
    return files


def inspect(path):
    # Keep literal strings for exact comparisons, including the text 'None'.
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = pd.read_csv(path, dtype=str).isna()
    blanks = raw.apply(lambda column: column.str.strip().eq(""))
    print(path, raw.shape)
    print(", ".join(raw.columns))
    counts = pd.DataFrame({
        "blank": blanks.sum(),
        "literal None": raw.eq("None").sum(),
        "pandas missing": missing.sum(),
    })
    print(counts.loc[counts.any(axis=1)])
    print("Totals:", counts.sum().to_dict())
    print("Rows with blanks:", blanks.any(axis=1).sum())
    print("Rows with pandas missing values:", missing.any(axis=1).sum())
    print("Duplicate rows:", raw.duplicated().sum())
    print("Unique IDs:", raw.id.nunique(), "Repeated IDs:", raw.id.duplicated().sum())
    if raw.empty or (missing.id | blanks.id).any() or not raw.id.is_unique:
        raise ValueError(f"Expected nonempty data with complete, unique IDs in {path}")
    return raw


def main():
    files = discover()
    features = inspect(files["features"])
    targets = inspect(files["targets"])
    # Distinct waterpoints can have identical reported attributes.
    patterns = features.drop(columns="id").value_counts()
    repeated = patterns[patterns > 1]
    print("Repeated feature groups, rows, excess rows:",
          len(repeated), repeated.sum(), (repeated - 1).sum())
    only_features = set(features.id) - set(targets.id)
    only_targets = set(targets.id) - set(features.id)
    print("Feature-only IDs:", len(only_features), "Target-only IDs:", len(only_targets))
    counts = targets.status_group.value_counts()
    print(pd.DataFrame({"rows": counts, "percent": (100 * counts / len(targets)).round(2)}))
    if only_features or only_targets or set(counts.index) != LABELS:
        raise ValueError("ID coverage or expected target classes failed validation")
    print("ID and target checks passed.")


if __name__ == "__main__":
    main()
