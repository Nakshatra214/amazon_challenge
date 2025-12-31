# Smart Product Pricing Challenge - Solution Documentation

## Methodology

Our solution combines multiple machine learning techniques to predict product prices based on textual descriptions and images:

### 1. Multi-Modal Approach
We use a multi-modal neural network that processes three types of input:
- **Textual Features**: Product descriptions, titles, and specifications from the [catalog_content](file:///c%3A/Users/Nilima%20Gautam/Desktop/Advanced%20Project/ml%20assignment/student_resource/dataset/train.csv#L1-L600210) field
- **Visual Features**: Product images from the [image_link](file:///c%3A/Users/Nilima%20Gautam/Desktop/Advanced%20Project/ml%20assignment/student_resource/dataset/train.csv#L1-L600210) field
- **Numerical Features**: Extracted quantitative information such as product quantity, unit measurements

### 2. Text Processing with Transformers
- We use **DistilBERT**, a lightweight transformer model, to encode textual product information
- DistilBERT provides a good balance between performance and computational efficiency
- The model extracts semantic features from product titles, descriptions, and specifications

### 3. Image Processing with CNN
- We employ **ResNet-50**, a proven convolutional neural network architecture, for image feature extraction
- Images are preprocessed and resized to 224x224 pixels
- The final classification layer is replaced with an identity layer to extract 2048-dimensional feature vectors

### 4. Numerical Feature Engineering
- We extract quantitative information from the catalog content:
  - Product quantity (Value field)
  - Unit type (Ounce, Count, Fl Oz)
- These features are processed through a small neural network to learn relevant representations

### 5. Feature Fusion and Prediction
- Text, image, and numerical features are concatenated and passed through a fusion network
- The fusion network consists of fully connected layers with dropout for regularization
- The final layer outputs a single value representing the predicted price

## Model Architecture

```
Text Input → DistilBERT Encoder → Text Features (768-dim)
Image Input → ResNet-50 Encoder → Image Features (2048-dim)
Numerical Input → FC Layers → Numerical Features (32-dim)

Concatenation → [Text; Image; Numerical] (3056-dim)
Fusion Network:
  - Linear(3056, 512) + ReLU + Dropout(0.3)
  - Linear(512, 256) + ReLU + Dropout(0.2)
  - Linear(256, 128) + ReLU
  - Linear(128, 1) → Price Prediction
```

## Training Process

1. **Data Preprocessing**:
   - Images are downloaded and preprocessed with standard normalization
   - Text is tokenized using DistilBERT tokenizer with max length of 512 tokens
   - Numerical features are extracted and standardized

2. **Training Configuration**:
   - Loss Function: Mean Squared Error (MSE)
   - Optimizer: AdamW with learning rate 1e-4
   - Batch Size: 16
   - Epochs: 5 (can be increased with more computational resources)
   - Learning Rate Scheduler: ReduceLROnPlateau

3. **Validation**:
   - Model performance is monitored on a validation set
   - Best model weights are saved based on validation loss

## Feature Engineering Techniques

### Text Features
- Full product descriptions are used without truncation of important information
- Transformer-based encoding captures semantic relationships between words

### Image Features
- Transfer learning with pre-trained ResNet-50 on ImageNet
- Images are normalized using standard ImageNet statistics

### Numerical Features
- Direct extraction of quantity information from structured text
- One-hot encoding of unit types (Ounce, Count, Fl Oz)

## Performance Optimization

1. **Model Efficiency**:
   - DistilBERT is 60% smaller and 60% faster than BERT while retaining 95% of its performance
   - Batch processing for efficient GPU utilization

2. **Regularization**:
   - Dropout layers (0.2-0.3) to prevent overfitting
   - Early stopping based on validation performance

3. **Ensemble Methods** (Future Improvement):
   - Multiple models with different architectures could be ensembled
   - Weighted averaging of predictions from different model types

## Expected SMAPE Performance

Our multi-modal approach should achieve a SMAPE well below 30% by:

1. Leveraging both textual and visual information for more accurate pricing
2. Using state-of-the-art transformer and CNN architectures
3. Careful feature engineering to extract relevant signals
4. Proper regularization to prevent overfitting

## Technical Requirements

- Python 3.7+
- PyTorch 1.9+
- Transformers library
- CUDA-compatible GPU (recommended but not required)

## Usage Instructions

1. Install requirements: `pip install -r requirements.txt`
2. Train the model: `python src/train.py`
3. Generate predictions: `python src/predict.py`

The output will be saved as `test_out.csv` in the required format.