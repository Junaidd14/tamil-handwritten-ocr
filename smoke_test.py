"""Synthetic check of loading, collation, forward pass and CTC loss."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image

from dataset import TamilOCRDataset, ocr_collate_fn
from model import TamilOCRModel


def main():
    vocab_path = Path(__file__).with_name("vocabulary.json")
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        Image.new("L", (80, 32), 255).save(root / "1.png")
        Image.new("L", (100, 32), 255).save(root / "2.png")
        labels = root / "labels.txt"
        labels.write_text("train/1.png தமிழ்\ntrain\\2.png அம்மா\n", encoding="utf-8")
        dataset = TamilOCRDataset(root, labels, vocab_file=vocab_path)
        batch = ocr_collate_fn([dataset[0], dataset[1]])
        for index in range(len(dataset)):
            sample = dataset[index]
            assert dataset.decode_text(sample["label"]) == sample["text"]
        model = TamilOCRModel(num_classes=vocab["vocab_size"]).eval()
        with torch.no_grad():
            output = model(batch["images"])
            assert output.shape == (2, 25, vocab["vocab_size"])
            loss = torch.nn.CTCLoss(blank=vocab["blank_id"])(
                output.log_softmax(2).permute(1, 0, 2),
                batch["labels"], batch["image_widths"] // 4, batch["label_lengths"],
            )
            assert torch.isfinite(loss)
        print("Synthetic OCR smoke test PASSED (not an accuracy measurement).")


if __name__ == "__main__":
    main()
