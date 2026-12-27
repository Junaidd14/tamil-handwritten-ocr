
import csv
import json
from pathlib import Path

import torch

from dataset import TamilOCRDataset
from model import TamilOCRModel

BASE = Path(__file__).resolve().parents[1]

VAL_DIR = BASE / "dataset/validationset/validationset/tamil/val"
VAL_LABELS = VAL_DIR.parent / "val.txt"

MODEL_PATH = BASE / "checkpoints/best_model.pth"
VOCAB_PATH = BASE / "src/vocabulary.json"

RESULTS_DIR = BASE / "results"
RESULTS_DIR.mkdir(exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Load vocabulary
with open(VOCAB_PATH, encoding="utf-8") as f:
    vocab = json.load(f)

id_to_char = vocab["id_to_char"]
blank_id = vocab["blank_id"]

# Load model
checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

num_classes = checkpoint[
    "model_state"
]["classifier.weight"].shape[0]

model = TamilOCRModel(
    num_classes=num_classes,
    hidden_size=128
).to(DEVICE)

model.load_state_dict(checkpoint["model_state"])
model.eval()

# Load validation data
dataset = TamilOCRDataset(
    image_dir=VAL_DIR,
    label_file=VAL_LABELS,
    augment=False
)

results = []

print("\nStarting confidence analysis...\n")

with torch.no_grad():

    for i in range(len(dataset)):

        sample = dataset[i]

        image = sample["image"].unsqueeze(0).to(DEVICE)
        actual = sample["text"]

        output = model(image)

        probabilities = output[0].softmax(dim=-1)

        scores, ids = probabilities.max(dim=-1)

        characters = []
        confidence_scores = []

        previous_id = None
        unmapped = False

        for char_id, score in zip(
            ids.tolist(), scores.tolist()
        ):

            if char_id == blank_id:
                previous_id = None
                continue

            if char_id != previous_id:

                char = id_to_char.get(str(char_id))

                if char is None:
                    unmapped = True
                    char = "\uFFFD"

                characters.append(char)
                confidence_scores.append(score)

            else:
                confidence_scores[-1] = max(
                    confidence_scores[-1], score
                )

            previous_id = char_id

        predicted = "".join(characters)

        confidence = (
            sum(confidence_scores)
            / len(confidence_scores)
            if confidence_scores else 0.0
        )

        correct = int(actual == predicted)

        results.append({
            "image": Path(sample["path"]).name,
            "actual": actual,
            "predicted": predicted,
            "confidence": confidence,
            "correct": correct,
            "valid_prediction": int(
                bool(predicted) and not unmapped
            )
        })

        if (i + 1) % 100 == 0:

            print(
                f"Processed {i + 1}/{len(dataset)} images"
            )


# Save individual predictions
output_file = RESULTS_DIR / "confidence_results.csv"

with open(
    output_file,
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)


# Confidence threshold analysis
print("\n" + "=" * 65)
print("CONFIDENCE THRESHOLD ANALYSIS")
print("=" * 65)

total = len(results)

accuracy = sum(r["correct"] for r in results) / total

print(f"Overall word accuracy: {accuracy * 100:.2f}%")

for threshold in [0.50, 0.60, 0.70, 0.80, 0.90, 0.95]:

    accepted = [
        r for r in results
        if r["confidence"] >= threshold
        and r["valid_prediction"]
    ]

    coverage = len(accepted) / total

    accepted_accuracy = (
        sum(r["correct"] for r in accepted) / len(accepted)
        if accepted else None
    )

    accuracy_text = (
        f"{accepted_accuracy * 100:.2f}%"
        if accepted_accuracy is not None else "N/A"
    )

    print(f"\nThreshold: {threshold * 100:.0f}%")
    print(f"Accepted words: {len(accepted)}/{total}")
    print(f"Coverage: {coverage * 100:.2f}%")
    print(f"Accepted word accuracy: {accuracy_text}")

print("\nResults saved to:", output_file)
print("\nANALYSIS COMPLETED")
    
