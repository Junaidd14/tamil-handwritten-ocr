from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import random
import os
import matplotlib.font_manager as fm
def find_tamil_font():
    custom = os.environ.get("TAMIL_FONT")
    if custom:
        if not Path(custom).is_file():
            raise FileNotFoundError(custom)
        return fm.FontProperties(fname=custom)
    for candidate in (Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "Nirmala.ttc",
                      Path("/usr/share/fonts/truetype/noto/NotoSansTamil-Regular.ttf")):
        if candidate.is_file():
            return fm.FontProperties(fname=str(candidate))
    for font in fm.fontManager.ttflist:
        if "tamil" in font.name.lower() or "nirmala" in font.name.lower():
            return fm.FontProperties(fname=font.fname)
    print("Warning: install Noto Sans Tamil or set TAMIL_FONT to a Tamil font file.")
    return fm.FontProperties()

tamil_font = find_tamil_font()

BASE = Path(__file__).resolve().parents[1] / "dataset"

IMAGE_DIR = BASE / "train" / "tamil" / "train"
LABEL_FILE = BASE / "train" / "tamil" / "train.txt"


def load_labels():

    labels = {}

    with open(LABEL_FILE, "r", encoding="utf-8") as f:

        for line in f:

            line = line.strip()

            if not line:
                continue

            if "\t" in line:
                parts = line.split("\t", 1)
            else:
                parts = line.split(maxsplit=1)

            if len(parts) != 2:
                continue

            image_path = Path(parts[0].replace("\\", "/")).name
            text = parts[1].strip()

            labels[image_path] = text

    return labels


def main():

    labels = load_labels()

    image_names = list(labels.keys())

    # Select 12 random samples
    samples = random.sample(
        image_names,
        min(12, len(image_names))
    )

    for image_name in samples:

        image_path = IMAGE_DIR / image_name

        try:
            image = Image.open(image_path)

            plt.figure(figsize=(10, 3))

            plt.imshow(
                image,
                cmap="gray"
            )

            plt.axis("off")

            plt.title(
            f"Ground Truth: {labels[image_name]}",
            fontsize=16,
            fontproperties=tamil_font
            )

            plt.tight_layout()

            plt.show()

        except Exception as e:

            print(
                f"Could not open {image_name}: {e}"
            )


if __name__ == "__main__":
    main()
