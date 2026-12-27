import os
from pathlib import Path
import json
import torch
import argparse
from torch.utils.data import DataLoader

from dataset import TamilOCRDataset, ocr_collate_fn
from model import TamilOCRModel


# ============================================================
# TAMIL OCR - MODEL EVALUATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

VAL_IMAGE_DIR = os.path.join(
    BASE_DIR,
    "dataset",
    "validationset",
    "validationset",
    "tamil",
    "val"
)

VAL_LABEL_FILE = os.path.join(
    BASE_DIR,
    "dataset",
    "validationset",
    "validationset",
    "tamil",
    "val.txt"
)

BEST_MODEL_PATH = os.path.join(
    BASE_DIR,
    "checkpoints",
    "best_model.pth"
)

VOCAB_PATH = os.path.join(
    BASE_DIR,
    "src",
    "vocabulary.json"
)

BATCH_SIZE = 4
NUM_CLASSES = 73
HIDDEN_SIZE = 128


# ============================================================
# DEVICE
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Evaluate Tamil OCR on labeled validation data")
    parser.add_argument("--checkpoint", default=str(BASE_DIR / "checkpoints" / "best_model.pth"))
    parser.add_argument("--legacy-decode", action="store_true", help="Skip unmapped IDs, matching old evaluation")
    args = parser.parse_args()
    BEST_MODEL_PATH = args.checkpoint

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 70)
    print("TAMIL OCR MODEL EVALUATION")
    print("=" * 70)

    print(f"\nDevice: {device}")


    # ============================================================
    # LOAD VOCABULARY
    # ============================================================

    with open(
        VOCAB_PATH,
        "r",
        encoding="utf-8"
    ) as f:

        vocabulary = json.load(f)


    # Convert JSON keys back to integers

    id_to_char = {
        int(k): v
        for k, v in vocabulary["id_to_char"].items()
    }


    # ============================================================
    # LOAD VALIDATION DATASET
    # ============================================================

    print("\n" + "=" * 70)
    print("LOADING VALIDATION DATASET")
    print("=" * 70)

    val_dataset = TamilOCRDataset(
        image_dir=VAL_IMAGE_DIR,
        label_file=VAL_LABEL_FILE
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=ocr_collate_fn,
        num_workers=0
    )

    print(f"\nValidation samples: {len(val_dataset):,}")
    print(f"Validation batches: {len(val_loader):,}")


    # ============================================================
    # LOAD MODEL
    # ============================================================

    print("\n" + "=" * 70)
    print("LOADING BEST MODEL")
    print("=" * 70)

    checkpoint = torch.load(BEST_MODEL_PATH, map_location=device, weights_only=True)
    if checkpoint.get("char_to_id", vocabulary["char_to_id"]) != vocabulary["char_to_id"]:
        raise ValueError("Checkpoint vocabulary differs from current mapping")
    NUM_CLASSES = checkpoint["model_state"]["classifier.weight"].shape[0]
    if NUM_CLASSES < max(id_to_char) + 1:
        raise ValueError("Checkpoint has fewer output classes than vocabulary")
    if NUM_CLASSES != len(id_to_char):
        print("Warning: checkpoint contains unmapped output IDs.")
        print("Unmapped predictions are counted as replacement characters unless --legacy-decode is used.")
    model = TamilOCRModel(num_classes=NUM_CLASSES, hidden_size=HIDDEN_SIZE)

    model.load_state_dict(
        checkpoint["model_state"]
    )

    model = model.to(device)
    model.eval()

    print(f"\nModel loaded from:")
    print(BEST_MODEL_PATH)

    print(f"\nModel validation loss: {checkpoint['val_loss']:.4f}")
    print(f"Model epoch: {checkpoint['epoch'] + 1}")


    # ============================================================
    # GREEDY CTC DECODER
    # ============================================================

    unmapped_predictions = [0]

    def decode_ctc(output):

        # output shape:
        # [time, classes]

        predicted_ids = torch.argmax(
            output,
            dim=1
        ).cpu().tolist()

        decoded = []

        previous_id = None

        for char_id in predicted_ids:

            if char_id == vocabulary["blank_id"]:
                previous_id = None
                continue

            # Remove repeated characters
            if char_id == previous_id:
                continue

            if char_id in id_to_char:
                decoded.append(
                    id_to_char[char_id]
                )

            else:
                unmapped_predictions[0] += 1
                if not args.legacy_decode:
                    decoded.append("\uFFFD")

            previous_id = char_id

        return "".join(decoded)


    # ============================================================
    # EDIT DISTANCE
    # ============================================================

    def edit_distance(reference, hypothesis):

        previous_row = list(range(len(hypothesis) + 1))

        for i, ref_char in enumerate(reference, start=1):

            current_row = [i]

            for j, hyp_char in enumerate(hypothesis, start=1):

                insertion = current_row[j - 1] + 1

                deletion = previous_row[j] + 1

                substitution = (
                    previous_row[j - 1]
                    + (ref_char != hyp_char)
                )

                current_row.append(
                    min(
                        insertion,
                        deletion,
                        substitution
                    )
                )

            previous_row = current_row

        return previous_row[-1]


    # ============================================================
    # EVALUATION
    # ============================================================

    print("\n" + "=" * 70)
    print("STARTING EVALUATION")
    print("=" * 70)

    total_distance = 0
    total_characters = 0

    correct_words = 0
    total_words = 0

    examples = []

    with torch.no_grad():

        for batch_index, batch in enumerate(val_loader):

            images = batch["images"].to(device)
            image_widths = batch["image_widths"].to(device)

            texts = batch["texts"]

            outputs = model(images)

            # outputs:
            # [batch, time, classes]

            for i in range(outputs.size(0)):

                # Actual output time for this image
                input_length = min(
                    int(image_widths[i].item() // 4),
                    outputs.size(1)
                )

                prediction = decode_ctc(
                    outputs[i, :input_length, :]
                )

                actual = texts[i]

                distance = edit_distance(
                    actual,
                    prediction
                )

                total_distance += distance
                total_characters += len(actual)

                total_words += 1

                if actual == prediction:
                    correct_words += 1

                # Store first 20 examples
                if len(examples) < 20:
                    examples.append(
                        (actual, prediction)
                    )

            if (batch_index + 1) % 50 == 0:

                print(
                    f"Processed "
                    f"{(batch_index + 1) * BATCH_SIZE:,}"
                    f"/{len(val_dataset):,} images"
                )


    # ============================================================
    # FINAL METRICS
    # ============================================================

    if total_characters > 0:

        cer = (
            total_distance
            / total_characters
        )

    else:

        cer = 0.0


    word_accuracy = (
        correct_words
        / total_words
    )


    print("\n" + "=" * 70)
    print("EVALUATION COMPLETE")
    print(f"Unmapped decoded IDs: {unmapped_predictions[0]}")
    print("=" * 70)

    print(
        f"\nCharacter Error Rate (CER): "
        f"{cer:.4f}"
    )

    print(
        f"Character Accuracy (1 - CER): "
        f"{(1 - cer) * 100:.2f}%"
    )

    print(
        f"Exact Word Accuracy: "
        f"{word_accuracy * 100:.2f}%"
    )

    print(
        f"\nCorrect words: "
        f"{correct_words}/{total_words}"
    )


    # ============================================================
    # SHOW EXAMPLES
    # ============================================================

    print("\n" + "=" * 70)
    print("PREDICTION EXAMPLES")
    print("=" * 70)

    for index, (actual, prediction) in enumerate(
        examples,
        start=1
    ):

        print(f"\nExample {index}")

        print(
            f"Actual    : {actual}"
        )

        print(
            f"Predicted : {prediction}"
        )

    print("\n" + "=" * 70)

if __name__ == "__main__":
    main()
