
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

DATASET_PATH = Path("data/PhiUSIIL_Phishing_URL_Dataset.csv")
OUTPUT_DIR = Path("data/processed")

def prepare_dataset():
    print("Loading dataset...")

    df = pd.read_csv(DATASET_PATH, low_memory=False)

    print("Original records:", len(df))

    # Keep only the URL and target label
    df = df[["URL", "label"]].copy()

    # Remove missing and duplicate records
    df.dropna(subset=["URL", "label"], inplace=True)
    df.drop_duplicates(subset=["URL"], inplace=True)

    # Keep valid target labels
    df = df[df["label"].isin([0, 1])]

    # Convert labels: 0 = phishing, 1 = legitimate
    df["label"] = df["label"].astype(int)

    # Rename columns
    df.rename(columns={"URL": "url"}, inplace=True)

    print("Cleaned records:", len(df))
    print("\nLabel distribution:")
    print(df["label"].value_counts())

    # Split dataset into training and testing sets
    X = df["url"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.DataFrame({
        "url": X_train,
        "label": y_train
    })

    test_df = pd.DataFrame({
        "url": X_test,
        "label": y_test
    })

    train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
    test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

    print("\nDataset preparation completed!")
    print("Training records:", len(train_df))
    print("Testing records:", len(test_df))
    print("Files saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    prepare_dataset()
