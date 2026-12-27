import os
import json
import unicodedata

import torch
from torch.utils.data import Dataset
from PIL import Image, ImageEnhance, ImageFilter

# ============================================================
# TAMIL OCR DATASET
# ============================================================

BASE_DIR = r"C:\Tamil_OCR"

VOCAB_FILE = os.path.join(
    BASE_DIR,
    "src",
    "vocabulary.json"
)


class TamilOCRDataset(Dataset):

    def __init__(
        self,
        image_dir,
        label_file,
        vocab_file=VOCAB_FILE,
        image_height=32,
        augment=False
    ):
        self.image_dir = image_dir
        self.label_file = label_file
        self.image_height = image_height
        self.augment = augment

        # ----------------------------------------------------
        # Load vocabulary
        # ----------------------------------------------------

        with open(vocab_file, "r", encoding="utf-8") as f:
            vocabulary = json.load(f)

        self.char_to_id = vocabulary["char_to_id"]
        self.id_to_char = vocabulary["id_to_char"]
        self.blank_id = vocabulary["blank_id"]

        # ----------------------------------------------------
        # Read labels
        # ----------------------------------------------------

        self.samples = []

        with open(label_file, "r", encoding="utf-8") as f:

            for line in f:

                line = line.strip()

                if not line:
                    continue

                # Split filename and text
                parts = line.split(None, 1)

                if len(parts) != 2:
                    continue

                image_path = parts[0]
                text = parts[1]

                # Normalize Tamil Unicode
                text = unicodedata.normalize("NFC", text)

                # ------------------------------------------------
                # Use only filename.
                #
                # This handles both:
                # train/1.jpg
                # test/0.jpg
                #
                # while using the actual image_dir.
                # ------------------------------------------------

                filename = os.path.basename(image_path)

                full_image_path = os.path.join(
                    image_dir,
                    filename
                )

                self.samples.append(
                    (full_image_path, text)
                )

        print("=" * 70)
        print("TAMIL OCR DATASET")
        print("=" * 70)

        print(f"Image directory : {image_dir}")
        print(f"Label file      : {label_file}")
        print(f"Samples         : {len(self.samples):,}")

        # ----------------------------------------------------
        # Verify files
        # ----------------------------------------------------

        missing = 0

        for image_path, _ in self.samples:

            if not os.path.exists(image_path):
                missing += 1

        print(f"Missing images  : {missing:,}")

        if missing > 0:
            print("\nWARNING: Some images are missing.")

        print("=" * 70)

    def __len__(self):
        return len(self.samples)

    def encode_text(self, text):

        encoded = []

        for char in text:

            if char not in self.char_to_id:

                raise ValueError(
                    f"Character not found in vocabulary: "
                    f"{char} U+{ord(char):04X}"
                )

            encoded.append(
                self.char_to_id[char]
            )

        return torch.tensor(
            encoded,
            dtype=torch.long
        )

    def decode_text(self, ids):

        chars = []

        for idx in ids:

            idx = int(idx)

            if idx == self.blank_id:
                continue

            char = self.id_to_char[str(idx)]

            chars.append(char)

        return "".join(chars)

    def __getitem__(self, index):

        image_path, text = self.samples[index]

        # ----------------------------------------------------
        # Load image
        # ----------------------------------------------------

        image = Image.open(image_path).convert("L")

        # ----------------------------------------------------
        # Data augmentation
        # Applied only to training images
        # ----------------------------------------------------

        if self.augment:

            import random

            # Small random rotation
            if random.random() < 0.5:
                angle = random.uniform(-3.0, 3.0)

                image = image.rotate(
                    angle,
                    resample=Image.Resampling.BILINEAR,
                    expand=False,
                    fillcolor=255
                )

            # Random contrast adjustment
            if random.random() < 0.3:
                factor = random.uniform(0.85, 1.15)

                image = ImageEnhance.Contrast(
                    image
                ).enhance(factor)

            # Random brightness adjustment
            if random.random() < 0.3:
                factor = random.uniform(0.90, 1.10)

                image = ImageEnhance.Brightness(
                    image
                ).enhance(factor)

            # Slight blur
            if random.random() < 0.1:
                image = image.filter(
                    ImageFilter.GaussianBlur(
                        radius=0.5
                    )
                )

        # ----------------------------------------------------
        # Preserve aspect ratio
        # ----------------------------------------------------

        original_width, original_height = image.size

        new_height = self.image_height

        new_width = max(
            1,
            round(
                original_width
                * new_height
                / original_height
            )
        )

        image = image.resize(
            (new_width, new_height),
            Image.Resampling.LANCZOS
        )

        # ----------------------------------------------------
        # Convert to tensor
        # ----------------------------------------------------

        image_tensor = torch.from_numpy(
            __import__("numpy").array(image)
        ).float()

        # 0-255 -> 0-1
        image_tensor = image_tensor / 255.0

        # Normalize around zero
        image_tensor = (image_tensor - 0.5) / 0.5

        # Add channel dimension
        #
        # [H, W]
        #   ↓
        # [1, H, W]
        #
        image_tensor = image_tensor.unsqueeze(0)

        # ----------------------------------------------------
        # Encode Tamil text
        # ----------------------------------------------------

        label_tensor = self.encode_text(text)

        return {
            "image": image_tensor,
            "label": label_tensor,
            "text": text,
            "path": image_path
        }


# ============================================================
# COLLATE FUNCTION
# ============================================================

def ocr_collate_fn(batch):

    # --------------------------------------------------------
    # Images have different widths.
    # Pad them to the largest width in the batch.
    # --------------------------------------------------------

    batch_size = len(batch)

    height = batch[0]["image"].shape[1]

    max_width = max(
        item["image"].shape[2]
        for item in batch
    )

    images = torch.zeros(
        batch_size,
        1,
        height,
        max_width,
        dtype=torch.float32
    )

    image_widths = []

    labels = []
    label_lengths = []

    for i, item in enumerate(batch):

        image = item["image"]

        _, _, width = image.shape

        images[
            i,
            :,
            :,
            :width
        ] = image

        image_widths.append(width)

        label = item["label"]

        labels.append(label)

        label_lengths.append(len(label))

    # --------------------------------------------------------
    # CTC expects labels as one continuous tensor.
    # --------------------------------------------------------

    labels = torch.cat(labels)

    return {
        "images": images,
        "labels": labels,
        "image_widths": torch.tensor(
            image_widths,
            dtype=torch.long
        ),
        "label_lengths": torch.tensor(
            label_lengths,
            dtype=torch.long
        ),
        "texts": [
            item["text"]
            for item in batch
        ],
        "paths": [
            item["path"]
            for item in batch
        ]
    }


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print("\nTesting training dataset...\n")

    train_dataset = TamilOCRDataset(
        image_dir=os.path.join(
            BASE_DIR,
            "dataset",
            "train",
            "tamil",
            "train"
        ),
        label_file=os.path.join(
            BASE_DIR,
            "dataset",
            "train",
            "tamil",
            "train.txt"
        )
    )

    # --------------------------------------------------------
    # Load first sample
    # --------------------------------------------------------

    sample = train_dataset[0]

    print("\nFIRST SAMPLE")
    print("-" * 70)

    print(f"Image path : {sample['path']}")
    print(f"Text       : {sample['text']}")
    print(f"Image shape: {sample['image'].shape}")
    print(f"Label      : {sample['label'].tolist()}")

    decoded = train_dataset.decode_text(
        sample["label"]
    )

    print(f"Decoded    : {decoded}")

    # --------------------------------------------------------
    # Verify decoding
    # --------------------------------------------------------

    if decoded == sample["text"]:
        print("\n✓ Label encoding/decoding PASSED")
    else:
        print("\n✗ Label encoding/decoding FAILED")

    # --------------------------------------------------------
    # Test batch
    # --------------------------------------------------------

    from torch.utils.data import DataLoader

    loader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=False,
        collate_fn=ocr_collate_fn
    )

    batch = next(iter(loader))

    print("\nBATCH TEST")
    print("-" * 70)

    print(f"Images shape    : {batch['images'].shape}")
    print(f"Labels shape    : {batch['labels'].shape}")
    print(f"Image widths    : {batch['image_widths'].tolist()}")
    print(f"Label lengths   : {batch['label_lengths'].tolist()}")

    print("\nTexts:")

    for text in batch["texts"]:
        print(f"  {text}")

    print("\n" + "=" * 70)
    print("DATASET TEST COMPLETED")
    print("=" * 70)