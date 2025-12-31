import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from model import MultiModalPricePredictor, ProductDataset, predict_prices
from utils import download_images
import os

def main():
    # Load test data
    print("Loading test data...")
    test_df = pd.read_csv('student_resource/dataset/test.csv')
    print(f"Test data loaded. Shape: {test_df.shape}")
    
    # Download all images for test data
    print("Downloading test images...")
    failed_downloads = download_images(test_df, image_dir='data/test_images')
    print(f"Failed downloads: {len(failed_downloads)}")
    
    # Initialize tokenizer
    print("Initializing tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')
    
    # Create dataset
    print("Creating dataset...")
    test_dataset = ProductDataset(test_df, image_dir='data/test_images', tokenizer=tokenizer, train_mode=False)
    
    # Create data loader
    print("Creating data loader...")
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
    
    # Initialize model
    print("Initializing model...")
    model = MultiModalPricePredictor()
    
    # Load trained model weights
    if os.path.exists('models/best_model.pth'):
        model.load_state_dict(torch.load('models/best_model.pth', map_location='cpu'))
        print("Loaded best model weights")
    elif os.path.exists('models/final_model.pth'):
        model.load_state_dict(torch.load('models/final_model.pth', map_location='cpu'))
        print("Loaded final model weights")
    else:
        print("No trained model found. Using untrained model.")
    
    # Make predictions
    print("Making predictions...")
    predictions = predict_prices(model, test_loader)
    
    # Ensure all predictions are positive
    predictions = np.maximum(predictions, 0.01)  # Minimum price of 0.01
    
    # Create submission dataframe
    submission_df = pd.DataFrame({
        'sample_id': test_df['sample_id'],
        'price': predictions
    })
    
    # Save submission file
    submission_df.to_csv('test_out.csv', index=False)
    print("Predictions saved to test_out.csv")
    
    # Display some statistics
    print(f"Prediction statistics:")
    print(f"  Mean price: {np.mean(predictions):.2f}")
    print(f"  Median price: {np.median(predictions):.2f}")
    print(f"  Min price: {np.min(predictions):.2f}")
    print(f"  Max price: {np.max(predictions):.2f}")

if __name__ == "__main__":
    main()