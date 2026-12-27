import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import TamilOCRDataset, ocr_collate_fn
from model import TamilOCRModel


# ============================================================
# TAMIL OCR - FULL TRAINING
# ============================================================

BASE_DIR = r"C:\Tamil_OCR"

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

NUM_CLASSES = 73
HIDDEN_SIZE = 128

CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "best_model.pth")
LAST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "last_model.pth")

os.makedirs(CHECKPOINT_DIR, exist_ok=True)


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

if os.path.exists(LAST_MODEL_PATH):

    print("\n" + "=" * 70)
    print("CHECKPOINT FOUND")
    print("=" * 70)

    try:

        checkpoint = torch.load(
            LAST_MODEL_PATH,
            map_location=device
        )

        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])

        start_epoch = checkpoint["epoch"] + 1
        best_val_loss = checkpoint["best_val_loss"]

        print(f"Resuming from epoch {start_epoch}")
        print(f"Best validation loss: {best_val_loss:.4f}")

    except Exception as e:

        print("\nCould not load checkpoint.")
        print("Starting training from scratch.")
        print(f"Reason: {e}")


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