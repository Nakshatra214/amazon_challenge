# Smart Product Pricing Challenge Solution

This repository contains a complete solution for the ML Challenge 2025 - Smart Product Pricing Challenge.

## Solution Overview

Our approach combines:
- **Computer Vision**: CNN (ResNet-50) for image feature extraction
- **Natural Language Processing**: Transformer model (DistilBERT) for text understanding
- **Deep Learning**: Multi-modal neural network for price prediction

## Project Structure

```
├── src/
│   ├── model.py          # Multi-modal neural network implementation
│   ├── train.py          # Training script
│   ├── predict.py        # Prediction script
│   └── utils.py          # Utility functions for image downloading
├── models/               # Directory for saved model weights
├── data/                 # Directory for downloaded images
├── student_resource/     # Provided dataset
├── Documentation.md      # Detailed approach documentation
├── requirements.txt      # Python dependencies
├── sample_code.py        # Sample prediction generator
├── main.py              # Main entry point
└── README.md            # This file
```

## Requirements

- Python 3.7+
- PyTorch
- Transformers
- Pandas
- NumPy
- Scikit-learn
- Pillow
- Requests
- Tqdm

## Installation

1. Install the required packages:
```bash
pip install -r requirements.txt
```

## Usage

### 1. Generate Sample Predictions (Quick Start)
```bash
python main.py --mode sample
```

### 2. Train the Model
```bash
python main.py --mode train --epochs 5 --batch_size 16
```

### 3. Generate Predictions
```bash
python main.py --mode predict
```

## Approach Details

Please refer to [Documentation.md](Documentation.md) for a detailed explanation of our methodology, model architecture, and feature engineering techniques.

## Expected Performance

Our multi-modal approach should achieve a SMAPE well below 30% by leveraging both textual and visual product information.

## Submission

The final predictions will be saved as `test_out.csv` in the required format.