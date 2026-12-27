import torch
import torch.nn as nn


# ============================================================
# TAMIL OCR MODEL
# CNN + BiLSTM + CTC
# ============================================================


class TamilOCRModel(nn.Module):

    def __init__(
        self,
        num_classes=73,
        hidden_size=128
    ):
        super().__init__()

        # ----------------------------------------------------
        # CNN
        # ----------------------------------------------------

        self.cnn = nn.Sequential(

            # 1 -> 32
            nn.Conv2d(
                1,
                32,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(
                kernel_size=2,
                stride=2
            ),

            # 32 -> 64
            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(
                kernel_size=2,
                stride=2
            ),

            # 64 -> 128
            nn.Conv2d(
                64,
                128,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            # Reduce height while preserving width
            nn.MaxPool2d(
                kernel_size=(2, 1),
                stride=(2, 1)
            )
        )

        # ----------------------------------------------------
        # After CNN:
        #
        # Input height = 32
        #
        # 32 -> 16 -> 8 -> 4
        #
        # Height becomes 4.
        #
        # We average over height to obtain a sequence
        # along the width dimension.
        # ----------------------------------------------------

        # CNN output channels = 128
        self.lstm_input_size = 128

        # ----------------------------------------------------
        # Bidirectional LSTM
        # ----------------------------------------------------

        self.lstm = nn.LSTM(
            input_size=self.lstm_input_size,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2
        )

        # ----------------------------------------------------
        # Classifier
        #
        # BiLSTM output:
        # hidden_size * 2
        #
        # 128 * 2 = 256
        #
        # Output = 73 classes
        # 72 Tamil characters + CTC blank
        # ----------------------------------------------------

        self.classifier = nn.Linear(
            hidden_size * 2,
            num_classes
        )

    def forward(self, x):

        # ----------------------------------------------------
        # CNN
        # ----------------------------------------------------

        x = self.cnn(x)

        # Shape:
        # [batch, 128, height, width]

        # ----------------------------------------------------
        # Average over height
        # ----------------------------------------------------

        x = x.mean(dim=2)

        # Shape:
        # [batch, 128, width]

        # ----------------------------------------------------
        # Convert to sequence
        # ----------------------------------------------------

        x = x.permute(
            0,
            2,
            1
        )

        # Shape:
        # [batch, width, 128]

        # ----------------------------------------------------
        # BiLSTM
        # ----------------------------------------------------

        x, _ = self.lstm(x)

        # Shape:
        # [batch, width, 256]

        # ----------------------------------------------------
        # Classifier
        # ----------------------------------------------------

        x = self.classifier(x)

        # Shape:
        # [batch, width, 73]

        return x


# ============================================================
# MODEL TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("TAMIL OCR MODEL TEST")
    print("=" * 70)

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"\nDevice: {device}")

    # --------------------------------------------------------
    # Create model
    # --------------------------------------------------------

    model = TamilOCRModel(
        num_classes=73,
        hidden_size=128
    )

    model = model.to(device)

    print("\nModel created successfully.")

    # --------------------------------------------------------
    # Count parameters
    # --------------------------------------------------------

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(
        f"Total parameters     : "
        f"{total_parameters:,}"
    )

    print(
        f"Trainable parameters : "
        f"{trainable_parameters:,}"
    )

    # --------------------------------------------------------
    # Dummy image
    # --------------------------------------------------------

    batch_size = 4
    image_height = 32
    image_width = 278

    dummy_input = torch.randn(
        batch_size,
        1,
        image_height,
        image_width
    ).to(device)

    print(
        f"\nInput shape          : "
        f"{tuple(dummy_input.shape)}"
    )

    # --------------------------------------------------------
    # Forward pass
    # --------------------------------------------------------

    model.eval()

    with torch.no_grad():

        output = model(dummy_input)

    print(
        f"Output shape         : "
        f"{tuple(output.shape)}"
    )

    # --------------------------------------------------------
    # Expected output
    # --------------------------------------------------------

    expected_batch = batch_size
    expected_classes = 73

    if (
        output.shape[0] == expected_batch
        and output.shape[2] == expected_classes
    ):

        print(
            "\n✓ Forward pass PASSED"
        )

    else:

        print(
            "\n✗ Forward pass FAILED"
        )

    # --------------------------------------------------------
    # Test CTC-compatible output
    # --------------------------------------------------------

    # CTC expects:
    #
    # [time, batch, classes]
    #
    ctc_output = output.permute(
        1,
        0,
        2
    )

    print(
        f"\nCTC output shape     : "
        f"{tuple(ctc_output.shape)}"
    )

    if ctc_output.shape[1] == batch_size:

        print(
            "✓ CTC shape PASSED"
        )

    else:

        print(
            "✗ CTC shape FAILED"
        )

    print("\n" + "=" * 70)
    print("MODEL TEST COMPLETED")
    print("=" * 70)