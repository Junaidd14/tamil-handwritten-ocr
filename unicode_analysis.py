from pathlib import Path
from collections import Counter
import unicodedata


# ============================================================
# PATH
# ============================================================

LABEL_FILE = Path(
    r"C:\Tamil_OCR\dataset\train\tamil\train.txt"
)


# ============================================================
# READ LABELS
# ============================================================

def load_labels():

    texts = []

    with open(
        LABEL_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        for line in f:

            line = line.rstrip("\n\r")

            if not line:
                continue

            if "\t" in line:
                parts = line.split("\t", 1)
            else:
                parts = line.split(maxsplit=1)

            if len(parts) == 2:

                text = parts[1].strip()

                texts.append(text)

    return texts


# ============================================================
# ANALYZE UNICODE
# ============================================================

def main():

    texts = load_labels()

    print("\n")
    print("=" * 80)
    print("TAMIL UNICODE ANALYSIS")
    print("=" * 80)

    print(f"\nTotal labeled samples: {len(texts):,}")

    # --------------------------------------------------------
    # Raw characters
    # --------------------------------------------------------

    character_counter = Counter()

    for text in texts:

        for char in text:

            character_counter[char] += 1

    print(
        f"Unique raw Unicode characters: "
        f"{len(character_counter)}"
    )

    # --------------------------------------------------------
    # Print every character
    # --------------------------------------------------------

    print("\n")
    print("=" * 80)
    print("UNICODE CHARACTER LIST")
    print("=" * 80)

    for i, (char, count) in enumerate(
        character_counter.most_common(),
        start=1
    ):

        codepoints = " ".join(
            f"U+{ord(c):04X}"
            for c in char
        )

        names = " + ".join(
            unicodedata.name(
                c,
                "UNKNOWN"
            )
            for c in char
        )

        print(
            f"{i:3d}. "
            f"{repr(char):8s} "
            f"{codepoints:15s} "
            f"{count:8d}  "
            f"{names}"
        )

    # --------------------------------------------------------
    # Unicode normalization comparison
    # --------------------------------------------------------

    print("\n")
    print("=" * 80)
    print("UNICODE NORMALIZATION")
    print("=" * 80)

    raw_text = "\n".join(texts)

    nfc_text = unicodedata.normalize(
        "NFC",
        raw_text
    )

    nfd_text = unicodedata.normalize(
        "NFD",
        raw_text
    )

    print(
        f"\nRaw length : {len(raw_text):,}"
    )

    print(
        f"NFC length : {len(nfc_text):,}"
    )

    print(
        f"NFD length : {len(nfd_text):,}"
    )

    # --------------------------------------------------------
    # NFC character vocabulary
    # --------------------------------------------------------

    nfc_counter = Counter(nfc_text)

    print(
        f"\nUnique characters after NFC: "
        f"{len(nfc_counter)}"
    )

    # --------------------------------------------------------
    # Example labels
    # --------------------------------------------------------

    print("\n")
    print("=" * 80)
    print("EXAMPLE LABELS")
    print("=" * 80)

    for text in texts[:20]:

        print(
            f"\nText: {text}"
        )

        print(
            "Characters:",
            [
                f"{c} (U+{ord(c):04X})"
                for c in text
            ]
        )

    print("\n")
    print("=" * 80)
    print("UNICODE ANALYSIS COMPLETED")
    print("=" * 80)


if __name__ == "__main__":
    main()