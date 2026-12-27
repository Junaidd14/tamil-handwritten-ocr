import os
from pathlib import Path
import json
import unicodedata


# ============================================================
# TAMIL OCR VOCABULARY BUILDER
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

LABEL_FILE = os.path.join(
    BASE_DIR,
    "dataset",
    "train",
    "tamil",
    "train.txt"
)

OUTPUT_FILE = os.path.join(
    BASE_DIR,
    "src",
    "vocabulary.json"
)


def read_labels():
    """Read all Tamil labels from train.txt."""

    texts = []

    with open(LABEL_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            # Format:
            # train/1.jpg <TAB> Tamil text
            parts = line.split(None, 1)

            if len(parts) != 2:
               continue

            text = parts[1]

            

            # Normalize Tamil text
            text = unicodedata.normalize("NFC", text)

            texts.append(text)

    return texts


def build_vocabulary(texts):
    """Create a character-to-ID vocabulary."""

    characters = set()

    for text in texts:
        for char in text:
            characters.add(char)

    # Sort Unicode characters for deterministic IDs
    characters = sorted(characters, key=ord)

    # CTC blank = 0
    char_to_id = {
        "<BLANK>": 0
    }

    for index, char in enumerate(characters, start=1):
        char_to_id[char] = index

    id_to_char = {
        str(index): char
        for char, index in char_to_id.items()
    }

    return char_to_id, id_to_char


def main():

    print("=" * 70)
    print("TAMIL OCR VOCABULARY BUILDER")
    print("=" * 70)

    print(f"\nLabel file:")
    print(LABEL_FILE)

    if not os.path.exists(LABEL_FILE):
        print("\nERROR: Label file not found.")
        return

    # --------------------------------------------------------
    # Read labels
    # --------------------------------------------------------

    texts = read_labels()

    print(f"\nTotal labels: {len(texts):,}")
    if not texts:
        raise ValueError("No labels found")

    # --------------------------------------------------------
    # Build vocabulary
    # --------------------------------------------------------

    char_to_id, id_to_char = build_vocabulary(texts)

    real_characters = len(char_to_id) - 1

    print(f"Unique Tamil characters: {real_characters}")
    print(f"CTC blank ID: 0")
    print(f"Total vocabulary size: {len(char_to_id)}")

    # --------------------------------------------------------
    # Display vocabulary
    # --------------------------------------------------------

    print("\nVOCABULARY")
    print("-" * 70)

    for char, index in char_to_id.items():

        if char == "<BLANK>":
            print(f"{index:3} -> <BLANK>")
        else:
            print(
                f"{index:3} -> {char} "
                f"(U+{ord(char):04X}) "
                f"{unicodedata.name(char, 'UNKNOWN')}"
            )

    # --------------------------------------------------------
    # Save vocabulary
    # --------------------------------------------------------

    vocabulary = {
        "blank_id": 0,
        "vocab_size": len(char_to_id),
        "char_to_id": char_to_id,
        "id_to_char": id_to_char
    }

    if Path(OUTPUT_FILE).exists():
        with open(OUTPUT_FILE, encoding="utf-8") as f:
            existing = json.load(f)
        if existing != vocabulary:
            raise RuntimeError("Vocabulary differs from existing mapping. Back it up and use a new checkpoint directory before rebuilding.")
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(
            vocabulary,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n" + "=" * 70)
    print("VOCABULARY SAVED")
    print("=" * 70)

    print(f"\nOutput:")
    print(OUTPUT_FILE)

    # --------------------------------------------------------
    # Test encoding / decoding
    # --------------------------------------------------------

    print("\nENCODING TEST")
    print("-" * 70)

    test_text = texts[0]

    encoded = [
        char_to_id[char]
        for char in test_text
    ]

    decoded = "".join(
        id_to_char[str(index)]
        for index in encoded
    )

    print(f"Original : {test_text}")
    print(f"Encoded  : {encoded}")
    print(f"Decoded  : {decoded}")

    if test_text == decoded:
        print("\n✓ Encoding/decoding test PASSED")
    else:
        print("\n✗ Encoding/decoding test FAILED")


if __name__ == "__main__":
    main()
