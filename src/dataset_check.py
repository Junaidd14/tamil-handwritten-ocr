from pathlib import Path
from PIL import Image
from collections import Counter


BASE = Path(__file__).resolve().parents[1] / "dataset"

TRAIN_DIR = BASE / "train" / "tamil" / "train"
TRAIN_TXT = BASE / "train" / "tamil" / "train.txt"

VAL_DIR = BASE / "validationset" / "validationset" / "tamil" / "val"
VAL_TXT = BASE / "validationset" / "validationset" / "tamil" / "val.txt"

TEST_DIR = BASE / "test" / "Tamil" / "test"
TEST_TXT = BASE / "test" / "Tamil" / "test.txt"


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def get_images(folder):

    return {
        file.name
        for file in folder.iterdir()
        if file.is_file()
        and file.suffix.lower() in IMAGE_EXTENSIONS
    }


def read_label_file(label_file):

    labeled = []
    unlabeled = []

    with open(label_file, "r", encoding="utf-8") as f:

        for line_number, line in enumerate(f, 1):

            line = line.rstrip("\n\r")

            if not line.strip():
                continue

            # Split on TAB first
            if "\t" in line:

                parts = line.split("\t", 1)

            else:

                parts = line.split(maxsplit=1)

            image_path = parts[0].strip()

            # Some dataset files contain only image paths
            if len(parts) == 1:

                unlabeled.append(image_path)

            else:

                text = parts[1].strip()

                labeled.append(
                    (image_path, text)
                )

    return labeled, unlabeled


def analyze_labeled_dataset(name, image_dir, label_file):

    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

    print("Image directory:")
    print(image_dir)

    print("\nLabel file:")
    print(label_file)

    images = get_images(image_dir)

    labeled, unlabeled = read_label_file(label_file)

    print(f"\nImages found       : {len(images):,}")
    print(f"Labeled entries    : {len(labeled):,}")
    print(f"Unlabeled entries  : {len(unlabeled):,}")

    print("\nFirst 10 samples:")

    for image_path, text in labeled[:10]:

        filename = Path(image_path.replace("\\", "/")).name

        print(
            f"{filename}  ->  {text}"
        )

    # --------------------------------------------------------
    # Correct image matching using filename only
    # --------------------------------------------------------

    missing = []

    for image_path, text in labeled:

        filename = Path(image_path.replace("\\", "/")).name

        if filename not in images:

            missing.append(filename)

    print(
        f"\nLabels without matching image: "
        f"{len(missing):,}"
    )

    # --------------------------------------------------------
    # Character statistics
    # --------------------------------------------------------

    all_text = "".join(
        text for _, text in labeled
    )

    characters = Counter(all_text)

    print(
        f"\nUnique Unicode characters: "
        f"{len(characters)}"
    )

    if labeled:

        lengths = [
            len(text)
            for _, text in labeled
        ]

        print(
            f"Minimum text length: "
            f"{min(lengths)}"
        )

        print(
            f"Maximum text length: "
            f"{max(lengths)}"
        )

        print(
            f"Average text length: "
            f"{sum(lengths) / len(lengths):.2f}"
        )

    print("\nMost common characters:")

    for char, count in characters.most_common(20):

        print(
            repr(char),
            "->",
            count
        )


def analyze_test_dataset(name, image_dir, label_file):

    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

    images = get_images(image_dir)

    labeled, unlabeled = read_label_file(label_file)

    print(f"\nImages found      : {len(images):,}")
    print(f"Labeled entries   : {len(labeled):,}")
    print(f"Image-list entries: {len(unlabeled):,}")

    print(
        "\nThis appears to be an unlabeled test set."
    )


# ============================================================
# MAIN
# ============================================================

def main():
    print("\nTAMIL OCR DATASET VERIFICATION")
    print("=" * 70)


    analyze_labeled_dataset(
        "TRAINING DATASET",
        TRAIN_DIR,
        TRAIN_TXT
    )


    analyze_labeled_dataset(
        "VALIDATION DATASET",
        VAL_DIR,
        VAL_TXT
    )


    if TEST_DIR.is_dir() and TEST_TXT.is_file():
        analyze_test_dataset("TEST DATASET", TEST_DIR, TEST_TXT)
    else:
        print("Optional test split not installed; skipping.")


    print("\n" + "=" * 70)
    print("DATASET CHECK COMPLETED")
    print("=" * 70)

if __name__ == "__main__":
    main()
