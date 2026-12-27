# Reliability-Aware Tamil Handwritten Word Recognition

## Project Overview

A deep learning-based Tamil handwritten word recognition system focused on recognition accuracy and prediction reliability under unseen writing and image conditions.

## Problem Statement

Traditional handwritten text recognition systems may produce incorrect predictions with high confidence when exposed to unfamiliar handwriting styles, noise, blur and other image degradations.

This project aims to investigate and address these reliability challenges.

## Technologies Used

- Python
- PyTorch
- Computer Vision
- Deep Learning
- Convolutional Neural Networks (CNN)
- Bidirectional LSTM (BiLSTM)
- Connectionist Temporal Classification (CTC)

## Model Architecture

```text
Handwritten Tamil Image
        |
        v
CNN - Feature Extraction
        |
        v
BiLSTM - Sequence Modelling
        |
        v
Linear Classification Layer
        |
        v
CTC Decoding
        |
        v
Predicted Tamil Word
```

## Dataset

IHTR 2023 Tamil Handwritten Word Dataset.

- Training samples: 75,736
- Validation samples: 1,000
- Test samples: 5,000
- Vocabulary size: 73, including the CTC blank token

## Preliminary Results

| Evaluation Metric | Result |
|---|---:|
| Character Accuracy (1 - CER) | 68.99% |
| Character Error Rate | 31.01% |
| Exact Word Accuracy | 32.60% |
| Best Validation Loss | 1.2769 |

These are preliminary baseline results obtained on the validation dataset.

## Implemented Features

- Tamil image preprocessing
- Unicode vocabulary generation
- CNN-BiLSTM recognition architecture
- CTC-based model training
- Character and word-level evaluation
- Dataset visualization and analysis

## Future Enhancements

- Prediction confidence estimation
- Temperature scaling and confidence calibration
- Robustness testing under unseen conditions
- Uncertainty estimation
- Human verification of unreliable predictions

## Project Status

Ongoing final-year research project. The baseline recognition model is implemented, while reliability-aware enhancements are under development.

## Author

Mohammed Junaid M

Integrated M.Tech CSE (Data Science)

Vellore Institute of Technology
