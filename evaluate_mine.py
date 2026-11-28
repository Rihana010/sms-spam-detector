import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import classification_report

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
UCI_PATH = BASE_DIR / "data" / "SMSSpamCollection"
EXTRA_PATH = BASE_DIR / "extra_train.csv"
DEFAULT_TEST = BASE_DIR / "fresh_test.csv"


def normalize(text):
    return " ".join(str(text).lower().split())


def load_test_set(path):
    df = pd.read_csv(path)
    missing = {"label", "text"} - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")

    df = df[["label", "text"]].copy()
    df["label"] = df["label"].astype("string").str.strip().str.lower()
    df["text"] = df["text"].astype("string").str.strip()
    df = df.dropna(subset=["label", "text"])
    df = df[df["text"] != ""].reset_index(drop=True)

    if df.empty:
        raise ValueError(f"No usable rows in {path.name}.")

    invalid = set(df["label"]) - {"ham", "spam"}
    if invalid:
        raise ValueError(f"Invalid labels in {path.name}: {sorted(invalid)}")

    df["y"] = (df["label"] == "spam").astype(int)
    return df


def training_texts():
    """Normalized text of every message the model was trained on."""
    texts = set()
    if UCI_PATH.is_file():
        uci = pd.read_csv(UCI_PATH, sep="\t", header=None, names=["label", "text"])
        texts.update(normalize(t) for t in uci["text"].dropna())
    if EXTRA_PATH.is_file():
        extra = pd.read_csv(EXTRA_PATH)
        texts.update(normalize(t) for t in extra["text"].dropna())
    return texts


def warn_on_leakage(test_df, train_texts):
    leaked = test_df[test_df["text"].map(normalize).isin(train_texts)]
    if leaked.empty:
        print("No test messages overlap with the training data.\n")
        return
    print(f"WARNING: {len(leaked)} test message(s) also appear in the training data:")
    for text in leaked["text"]:
        print(f"  - {text[:80]}")
    print()


def main():
    test_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_TEST

    if not MODEL_PATH.is_file():
        sys.exit("model.joblib not found. Run: python train.py")

    model = joblib.load(MODEL_PATH)
    test_df = load_test_set(test_path)

    warn_on_leakage(test_df, training_texts())

    texts = test_df["text"].tolist()
    preds = model.predict(texts)
    probs = model.predict_proba(texts)[:, 1]

    results = test_df[["label"]].copy()
    results["pred"] = ["spam" if p == 1 else "ham" for p in preds]
    results["spam_prob"] = probs.round(2)
    results["text"] = test_df["text"]
    print(results.to_string())
    print()

    print(
        classification_report(
            test_df["y"],
            preds,
            labels=[0, 1],
            target_names=["ham", "spam"],
            zero_division=0,
        )
    )


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        sys.exit(f"Error: {error}")
