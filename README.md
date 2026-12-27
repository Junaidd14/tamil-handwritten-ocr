# Reliability-Aware Tamil Handwritten Word Recognition

A deep learning-based Tamil handwritten word recognition system with an interactive Streamlit interface, confidence estimation and selective prediction.

## Features

- Handwritten Tamil word recognition
- CNN-BiLSTM-CTC architecture
- Image preprocessing and data augmentation
- Unicode-based Tamil text processing
- Raw prediction confidence estimation
- Adjustable confidence threshold
- Manual verification recommendation
- Download recognized Tamil text
- Confidence threshold performance analysis

## Technology Stack

- Python
- PyTorch
- Streamlit
- NumPy
- Pillow
- Matplotlib

## Model Architecture

Input Image → Preprocessing → CNN → BiLSTM → Linear Classifier → CTC Decoding → Tamil Text → Confidence-Based Decision

## Dataset

IHTR 2023 Tamil Handwritten Word Dataset.

- Training images: 75,736
- Validation images: 1,000
- Test images: 5,000

## Experimental Results

### Baseline Recognition Performance

| Metric | Result |
|---|---:|
| Character Accuracy (1 − CER) | 68.99% |
| Character Error Rate | 31.01% |
| Exact Word Accuracy | 32.60% |
| Best Validation Loss | 1.2769 |

### Confidence-Based Selective Recognition

| Confidence Threshold | Coverage | Accepted Word Accuracy |
|---|---:|---:|
| No threshold | 100% | 32.80% |
| 50% | 92.80% | 35.34% |
| 90% | 41.50% | 65.06% |
| 95% | 25.00% | 78.00% |

The confidence analysis uses single-image inference. At a raw confidence threshold of 95%, accepted word accuracy reaches 78%, compared with an overall word accuracy of 32.80%.

This improvement reflects selective acceptance rather than an increase in overall model accuracy.

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Running the Application

Place the compatible trained checkpoint at `checkpoints/best_model.pth`.

Run the Streamlit application:

```bash
streamlit run app.py
```

Upload a handwritten Tamil word image and click Recognize Text.

## Model Training

After obtaining and arranging the IHTR 2023 Tamil dataset according to the source code's expected directory structure, run:

```bash
python src/train.py
```

## Model Evaluation

```bash
python src/evaluate.py
```

## Confidence Analysis

```bash
python src/confidence_analysis.py
```

## Limitations

- Currently supports single handwritten words.
- Raw confidence scores are not yet calibrated.
- Recognition accuracy requires further improvement.
- Dataset and trained checkpoints are not included in this repository.

## Future Enhancements

- Confidence calibration
- Unseen writing condition evaluation
- Model accuracy improvement
- Risk–coverage analysis
- Robustness against noise, blur and unfamiliar handwriting

## Project Status

Working OCR prototype with ongoing reliability-aware research.
## Application Screenshots

### User Interface

![Application Interface](screenshots/app_interface.png)

### Recognition and Confidence Estimation

![Prediction Result](screenshots/prediction_result.png)
