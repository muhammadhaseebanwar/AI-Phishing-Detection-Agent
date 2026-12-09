
from pathlib import Path

import pandas as pd
from datasets import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "message_dataset"

DATASET_NAME = "rasheq/scam-shield-sms"

SPLITS = ["train", "validation", "test"]


def normalize_text(text):
    return " ".join(str(text).lower().split())


def prepare_message_dataset():
    print("=" * 60)
    print("MESSAGE DATASET PREPARATION AND AUDIT")
    print("=" * 60)

    print("\nDownloading/loading dataset...")
    dataset = load_dataset(DATASET_NAME)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dataframes = {}

    for split in SPLITS:
        print(f"\nProcessing {split} split...")

        df = dataset[split].to_pandas()

        required_columns = [
            "text",
            "label",
            "family",
            "channel",
            "origin",
            "source"
        ]

        missing_columns = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing columns in {split}: {missing_columns}"
            )

        df = df[required_columns].copy()

        missing_count = df["text"].isna().sum()
        duplicate_count = df.duplicated(
            subset=["text"]
        ).sum()

        df["normalized_text"] = df["text"].apply(
            normalize_text
        )

        normalized_duplicates = df.duplicated(
            subset=["normalized_text"]
        ).sum()

        dataframes[split] = df

        output_path = OUTPUT_DIR / f"{split}.csv"

        df.to_csv(output_path, index=False)

        print("Total messages:", len(df))
        print("Missing messages:", missing_count)
        print("Exact duplicates:", duplicate_count)
        print("Normalized duplicates:", normalized_duplicates)
        print("Saved:", output_path)

        print("\nClass distribution:")
        print(df["label"].value_counts())

    print("\n" + "=" * 60)
    print("CROSS-SPLIT DUPLICATE CHECK")
    print("=" * 60)

    for i, first_split in enumerate(SPLITS):
        for second_split in SPLITS[i + 1:]:

            first_texts = set(
                dataframes[first_split]["normalized_text"]
            )

            second_texts = set(
                dataframes[second_split]["normalized_text"]
            )

            overlap = first_texts.intersection(second_texts)

            print(
                f"{first_split} vs {second_split}: "
                f"{len(overlap)} matching messages"
            )

    print("\n" + "=" * 60)
    print("DATASET AUDIT COMPLETED")
    print("=" * 60)

    print("\nDataset location:", OUTPUT_DIR)


if __name__ == "__main__":
    prepare_message_dataset()
