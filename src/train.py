import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from model import MultiModalPricePredictor, ProductDataset, train_model, predict_prices, calculate_smape
from utils import download_images
import os
import argparse
import torch.cuda.amp as amp  # Add this import

def main():
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load data
    print("Loading training data...")
    train_df = pd.read_csv('student_resource/dataset/train.csv')
    
    # Use only 10,000 samples for faster training
    train_df = train_df.sample(n=min(10000, len(train_df)), random_state=42)
    
    print(f"Training data loaded. Shape: {train_df.shape}")
    
    # Load test data
    print("Loading test data...")
    test_df = pd.read_csv('student_resource/dataset/test.csv')
    print(f"Test data loaded. Shape: {test_df.shape}")
    
    # Download all training images
    print("Downloading all training images...")
    failed_downloads = download_images(train_df, image_dir='data/train_images')
    print(f"Failed downloads: {len(failed_downloads)}")
    
    # Skip downloading test images as user will handle it themselves
    print("Skipping test image download as user will handle it.")
    
    # Initialize tokenizer
    print("Initializing tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')
    
    # Create datasets (will need to adjust test_dataset creation later)
    print("Creating datasets...")
    train_dataset = ProductDataset(train_df, image_dir='data/train_images', tokenizer=tokenizer, cache_features=True)
    # For now, we'll still create a small sample of test dataset for training to work
    # In a full implementation, this would be adjusted when actual test images are available
    test_sample = test_df.sample(n=min(100, len(test_df)), random_state=42)
    test_dataset = ProductDataset(test_sample, image_dir='data/test_images', tokenizer=tokenizer, train_mode=False, cache_features=True)
    
    # Create data loaders with optimized settings
    print("Creating data loaders...")
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4, pin_memory=True, prefetch_factor=2)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4, pin_memory=True, prefetch_factor=2)
    
    # Initialize model
    print("Initializing model...")
    model = MultiModalPricePredictor().to(device)
    
    # Use mixed precision training for faster computation
    scaler = amp.GradScaler()
    
    # Train model with optimized settings
    print("Training model...")
    trained_model = train_model(model, train_loader, test_loader, num_epochs=5, learning_rate=1e-4, device=device, scaler=scaler, patience=3)
    
    # Save final model
    print("Saving final model...")
    torch.save(trained_model.state_dict(), 'models/final_model.pth')
    print("Model saved successfully!")
    
    print("Training completed!")

if __name__ == "__main__":
    main()