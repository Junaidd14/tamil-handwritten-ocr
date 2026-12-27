import os
from pathlib import Path
import torch
import argparse
import json
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import TamilOCRDataset, ocr_collate_fn
from model import TamilOCRModel


# ============================================================
# TAMIL OCR - FULL TRAINING
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

# ------------------------------------------------------------
# DATASET PATHS
# ------------------------------------------------------------

TRAIN_IMAGE_DIR = os.path.join(
    BASE_DIR, "dataset", "train", "tamil", "train"
)

TRAIN_LABEL_FILE = os.path.join(
    BASE_DIR, "dataset", "train", "tamil", "train.txt"
)

VAL_IMAGE_DIR = os.path.join(
    BASE_DIR, "dataset", "validationset",
    "validationset", "tamil", "val"
)

VAL_LABEL_FILE = os.path.join(
    BASE_DIR, "dataset", "validationset",
    "validationset", "tamil", "val.txt"
)


# ------------------------------------------------------------
# TRAINING SETTINGS
# ------------------------------------------------------------

BATCH_SIZE = 4
EPOCHS = 5
LEARNING_RATE = 0.001

NUM_CLASSES = None
HIDDEN_SIZE = 128

CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "best_model.pth")
LAST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "last_model.pth")

def main():
    parser = argparse.ArgumentParser(description="Train Tamil OCR")
    parser.add_argument("--epochs", type=int, default=5, help="Total epochs, including resumed epochs")
    parser.add_argument("--checkpoint-dir", default=str(BASE_DIR / "checkpoints"), help="Use a separate directory for fresh experiments")
    args = parser.parse_args()
    EPOCHS = args.epochs
    if EPOCHS < 1:
        parser.error("--epochs must be positive")
    CHECKPOINT_DIR = Path(args.checkpoint_dir)
    BEST_MODEL_PATH = CHECKPOINT_DIR / "best_model.pth"
    LAST_MODEL_PATH = CHECKPOINT_DIR / "last_model.pth"
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    with open(BASE_DIR / "src" / "vocabulary.json", encoding="utf-8") as f:
        vocabulary = json.load(f)
    NUM_CLASSES = max(vocabulary["char_to_id"].values()) + 1
    resume_checkpoint = None
    if LAST_MODEL_PATH.exists():
        resume_checkpoint = torch.load(LAST_MODEL_PATH, map_location="cpu", weights_only=True)
        if resume_checkpoint.get("char_to_id", vocabulary["char_to_id"]) != vocabulary["char_to_id"]:
            raise ValueError("Checkpoint vocabulary differs from the current vocabulary")
        NUM_CLASSES = resume_checkpoint["model_state"]["classifier.weight"].shape[0]
        if NUM_CLASSES < max(vocabulary["char_to_id"].values()) + 1:
            raise ValueError("Checkpoint has fewer output classes than vocabulary")
        if NUM_CLASSES != len(vocabulary["char_to_id"]):
            print("Warning: resuming a legacy checkpoint with an unmapped output class.")
    elif BEST_MODEL_PATH.exists():
        raise FileExistsError("Best checkpoint exists but last checkpoint is missing. Use --checkpoint-dir for a fresh run.")


    # ------------------------------------------------------------
    # DEVICE
    # ------------------------------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 70)
    print("TAMIL OCR FULL TRAINING")
    print("=" * 70)

    print(f"\nDevice       : {device}")
    print(f"Batch size   : {BATCH_SIZE}")
    print(f"Epochs       : {EPOCHS}")
    print(f"Learning rate: {LEARNING_RATE}")

    if device.type == "cpu":
        print("\nCPU training mode enabled.")


    # ============================================================
    # DATASETS
    # ============================================================

    print("\n" + "=" * 70)
    print("LOADING DATASETS")
    print("=" * 70)

    train_dataset = TamilOCRDataset(
        image_dir=TRAIN_IMAGE_DIR,
        label_file=TRAIN_LABEL_FILE,
        augment=True
    )

    val_dataset = TamilOCRDataset(
        image_dir=VAL_IMAGE_DIR,
        label_file=VAL_LABEL_FILE,
        augment=False
    )

    print(f"\nTraining samples  : {len(train_dataset):,}")
    print(f"Validation samples: {len(val_dataset):,}")


    # ============================================================
    # DATA LOADERS
    # ============================================================

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=ocr_collate_fn,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=ocr_collate_fn,
        num_workers=0
    )

    print(f"Training batches  : {len(train_loader):,}")
    print(f"Validation batches: {len(val_loader):,}")


    # ============================================================
    # MODEL
    # ============================================================

    print("\n" + "=" * 70)
    print("CREATING MODEL")
    print("=" * 70)

    model = TamilOCRModel(
        num_classes=NUM_CLASSES,
        hidden_size=HIDDEN_SIZE
    )

    model = model.to(device)

    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")


    # ============================================================
    # CTC LOSS
    # ============================================================

    criterion = nn.CTCLoss(
        blank=0,
        zero_infinity=True
    )


    # ============================================================
    # OPTIMIZER
    # ============================================================

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )


    # ============================================================
    # RESUME FROM CHECKPOINT
    # ============================================================

    start_epoch = 0
    best_val_loss = float("inf")

    if resume_checkpoint is not None:
        model.load_state_dict(resume_checkpoint["model_state"])
        optimizer.load_state_dict(resume_checkpoint["optimizer_state"])
        start_epoch = resume_checkpoint["epoch"] + 1
        best_val_loss = resume_checkpoint["best_val_loss"]
        print(f"Resuming after epoch {start_epoch}; best validation loss: {best_val_loss:.4f}")
        if start_epoch >= EPOCHS:
            print("Requested total epochs already completed. Increase --epochs to continue.")
            return


    # ============================================================
    # CTC LOSS FUNCTION
    # ============================================================

    def calculate_ctc_loss(images, labels, label_lengths, image_widths):

        outputs = model(images)

        # Model output:
        # [batch, time, classes]
        #
        # CTC expects:
        # [time, batch, classes]
        outputs = outputs.log_softmax(2)

        outputs = outputs.permute(1, 0, 2)

        # Use the ORIGINAL width of each image.
        # CNN reduces width by a factor of 4.

        input_lengths = (
            image_widths // 4
        ).to(device)

        # Make sure lengths never exceed actual output time

        input_lengths = torch.clamp(
            input_lengths,
            max=outputs.size(0)
        )

        loss = criterion(
            outputs,
            labels,
            input_lengths,
            label_lengths
        )

        return loss


    # ============================================================
    # TRAINING LOOP
    # ============================================================

    print("\n" + "=" * 70)
    print("STARTING TRAINING")
    print("=" * 70)

    for epoch in range(start_epoch, EPOCHS):

        model.train()

        train_loss = 0.0

        print(
            f"\nEpoch {epoch + 1}/{EPOCHS}"
        )

        print("-" * 70)

        for batch_index, batch in enumerate(train_loader):

            images = batch["images"].to(device)

            labels = batch["labels"].to(device)

            label_lengths = batch["label_lengths"].to(device)
            image_widths = batch["image_widths"].to(device)

            # ----------------------------------------------------
            # Forward + Backpropagation
            # ----------------------------------------------------

            optimizer.zero_grad()

            loss = calculate_ctc_loss(
            images,
            labels,
            label_lengths,
            image_widths

            )

            loss.backward()

            # Prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0
            )

            optimizer.step()

            train_loss += loss.item()

            # ----------------------------------------------------
            # Progress
            # ----------------------------------------------------

            if batch_index % 100 == 0:

                print(
                    f"Batch {batch_index + 1:5d}/{len(train_loader):5d} "
                    f"| Loss: {loss.item():.4f}"
                )

        average_train_loss = train_loss / len(train_loader)


        # ========================================================
        # VALIDATION
        # ========================================================

        model.eval()

        val_loss = 0.0

        with torch.no_grad():

            for batch in val_loader:

                images = batch["images"].to(device)

                labels = batch["labels"].to(device)

                label_lengths = batch["label_lengths"].to(device)

                image_widths = batch["image_widths"].to(device)

                loss = calculate_ctc_loss(
                    images,
                    labels,
                    label_lengths,
                    image_widths
                )

                val_loss += loss.item()

        average_val_loss = val_loss / len(val_loader)


        # ========================================================
        # EPOCH RESULT
        # ========================================================

        print("\n" + "=" * 70)

        print(
            f"Epoch {epoch + 1} completed"
        )

        print(
            f"Training loss  : {average_train_loss:.4f}"
        )

        print(
            f"Validation loss : {average_val_loss:.4f}"
        )

        print("=" * 70)


        # ========================================================
        # UPDATE BEST MODEL
        # ========================================================

        if average_val_loss < best_val_loss:

            best_val_loss = average_val_loss

            torch.save(
                {
                    "model_state": model.state_dict(),
                "char_to_id": vocabulary["char_to_id"],
                    "val_loss": average_val_loss,
                    "epoch": epoch
                },
                BEST_MODEL_PATH
            )

            print(
                f"NEW BEST MODEL SAVED!"
            )

            print(
                f"Best validation loss: {best_val_loss:.4f}"
            )


        # ========================================================
        # SAVE LAST CHECKPOINT
        # ========================================================

        checkpoint = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "char_to_id": vocabulary["char_to_id"],
            "optimizer_state": optimizer.state_dict(),
            "train_loss": average_train_loss,
            "val_loss": average_val_loss,
            "best_val_loss": best_val_loss
        }

        torch.save(
            checkpoint,
            LAST_MODEL_PATH
        )

        print(
            f"Checkpoint saved: {LAST_MODEL_PATH}"
        )


    # ============================================================
    # COMPLETE
    # ============================================================

    print("\n" + "=" * 70)
    print("TRAINING COMPLETED")
    print("=" * 70)

    print(f"\nBest model:")
    print(BEST_MODEL_PATH)

    print(f"\nLast checkpoint:")
    print(LAST_MODEL_PATH)

    print(f"\nBest validation loss: {best_val_loss:.4f}")

if __name__ == "__main__":
    main()
