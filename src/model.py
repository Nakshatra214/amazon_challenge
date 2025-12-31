import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import os
from tqdm import tqdm
import requests
from io import BytesIO
import warnings
warnings.filterwarnings('ignore')

# Custom dataset class
class ProductDataset(Dataset):
    def __init__(self, df, image_dir='images', tokenizer=None, max_length=512, train_mode=True, cache_features=False):
        self.df = df
        self.image_dir = image_dir
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.train_mode = train_mode
        self.cache_features = cache_features
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Cache for features
        self.cached_data = {}
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        # Check if we have cached data
        if self.cache_features and idx in self.cached_data:
            return self.cached_data[idx]
            
        row = self.df.iloc[idx]
        sample_id = row['sample_id']
        
        # Process text
        text = str(row['catalog_content'])
        if self.tokenizer:
            encoding = self.tokenizer(
                text,
                truncation=True,
                padding='max_length',
                max_length=self.max_length,
                return_tensors='pt'
            )
            input_ids = encoding['input_ids'].flatten()
            attention_mask = encoding['attention_mask'].flatten()
        else:
            input_ids = torch.zeros(self.max_length, dtype=torch.long)
            attention_mask = torch.zeros(self.max_length, dtype=torch.long)
        
        # Process image
        image_tensor = torch.zeros(3, 224, 224)  # Default tensor if no image
        image_path = os.path.join(self.image_dir, f"{sample_id}.jpg")
        if os.path.exists(image_path):
            try:
                image = Image.open(image_path).convert('RGB')
                image_tensor = self.transform(image)
            except Exception as e:
                print(f"Error loading image for {sample_id}: {e}")
        
        # Extract numerical features from catalog_content
        value, unit_oz, unit_count, unit_fl_oz = self.extract_numerical_features(text)
        
        # Combine all features
        numerical_features = torch.tensor([value, unit_oz, unit_count, unit_fl_oz], dtype=torch.float)
        
        result = {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'image': image_tensor,
            'numerical_features': numerical_features
        }
        
        if self.train_mode:
            price = torch.tensor(row['price'], dtype=torch.float)
            result['price'] = price
        
        # Cache the result if needed
        if self.cache_features:
            self.cached_data[idx] = result
            
        return result
    
    def extract_numerical_features(self, text):
        """Extract numerical features from catalog content"""
        # Default values
        value = 0.0
        unit_oz = 0.0
        unit_count = 0.0
        unit_fl_oz = 0.0
        
        # Look for patterns like "Value: X.X" and "Unit: Y"
        lines = text.split('\n')
        for line in lines:
            if line.startswith('Value:'):
                try:
                    value = float(line.split(':')[1].strip())
                except:
                    pass
            elif line.startswith('Unit:'):
                unit = line.split(':')[1].strip().lower()
                if 'oz' in unit and 'fl' not in unit:
                    unit_oz = 1.0
                elif 'count' in unit:
                    unit_count = 1.0
                elif 'fl' in unit:
                    unit_fl_oz = 1.0
                    
        return value, unit_oz, unit_count, unit_fl_oz

# Multi-modal model combining text, image, and numerical features
class MultiModalPricePredictor(nn.Module):
    def __init__(self, text_model_name='distilbert-base-uncased', freeze_text_encoder=False):
        super(MultiModalPricePredictor, self).__init__()
        
        # Text encoder
        self.text_encoder = AutoModel.from_pretrained(text_model_name)
        self.text_hidden_size = self.text_encoder.config.hidden_size
        
        if freeze_text_encoder:
            for param in self.text_encoder.parameters():
                param.requires_grad = False
        
        # Image encoder (using ResNet50)
        self.image_encoder = models.resnet50(pretrained=True)
        # Replace the final layer to get features instead of classification
        self.image_encoder.fc = nn.Identity()
        self.image_feature_size = 2048
        
        # Numerical features processor
        self.numerical_processor = nn.Sequential(
            nn.Linear(4, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU()
        )
        
        # Fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(self.text_hidden_size + self.image_feature_size + 32, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        
    def forward(self, input_ids, attention_mask, image, numerical_features):
        # Process text
        text_outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        text_features = text_outputs.last_hidden_state[:, 0, :]  # CLS token
        
        # Process image
        image_features = self.image_encoder(image)
        
        # Process numerical features
        numerical_features = self.numerical_processor(numerical_features)
        
        # Concatenate all features
        combined_features = torch.cat([text_features, image_features, numerical_features], dim=1)
        
        # Final prediction
        output = self.fusion(combined_features)
        return output.squeeze()

# Training function
def train_model(model, train_loader, val_loader, num_epochs=10, learning_rate=1e-4, device=None, scaler=None, accumulation_steps=4, patience=3):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
    
    best_val_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        optimizer.zero_grad()
        
        for i, batch in enumerate(tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} - Training')):
            # Move data to device
            input_ids = batch['input_ids'].to(device, non_blocking=True)
            attention_mask = batch['attention_mask'].to(device, non_blocking=True)
            image = batch['image'].to(device, non_blocking=True)
            numerical_features = batch['numerical_features'].to(device, non_blocking=True)
            price = batch['price'].to(device, non_blocking=True)
            
            # Forward pass with mixed precision
            if scaler is not None:
                # Use mixed precision training
                with torch.cuda.amp.autocast():
                    outputs = model(input_ids, attention_mask, image, numerical_features)
                    loss = criterion(outputs, price)
                    loss = loss / accumulation_steps  # Normalize loss
                
                # Backward pass with scaler
                scaler.scale(loss).backward()
            else:
                # Standard training
                outputs = model(input_ids, attention_mask, image, numerical_features)
                loss = criterion(outputs, price)
                loss = loss / accumulation_steps  # Normalize loss
                loss.backward()
            
            # Accumulate gradients
            if (i + 1) % accumulation_steps == 0 or (i + 1) == len(train_loader):
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad()
            
            train_loss += loss.item() * accumulation_steps  # Denormalize for reporting
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f'Epoch {epoch+1}/{num_epochs} - Validation'):
                input_ids = batch['input_ids'].to(device, non_blocking=True)
                attention_mask = batch['attention_mask'].to(device, non_blocking=True)
                image = batch['image'].to(device, non_blocking=True)
                numerical_features = batch['numerical_features'].to(device, non_blocking=True)
                price = batch['price'].to(device, non_blocking=True)
                
                if scaler is not None:
                    with torch.cuda.amp.autocast():
                        outputs = model(input_ids, attention_mask, image, numerical_features)
                        loss = criterion(outputs, price)
                else:
                    outputs = model(input_ids, attention_mask, image, numerical_features)
                    loss = criterion(outputs, price)
                val_loss += loss.item()
        
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        
        scheduler.step(val_loss)
        
        print(f'Epoch {epoch+1}/{num_epochs}:')
        print(f'  Train Loss: {train_loss:.4f}')
        print(f'  Val Loss: {val_loss:.4f}')
        print(f'  LR: {optimizer.param_groups[0]["lr"]:.6f}')
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), 'models/best_model.pth')
            print(f'  Saved new best model with val loss: {val_loss:.4f}')
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f'  Early stopping triggered after {patience} epochs without improvement.')
                break
    
    return model

# Prediction function
def predict_prices(model, test_loader):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()
    
    predictions = []
    with torch.no_grad():
        for batch in tqdm(test_loader, desc='Predicting'):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            image = batch['image'].to(device)
            numerical_features = batch['numerical_features'].to(device)
            
            outputs = model(input_ids, attention_mask, image, numerical_features)
            predictions.extend(outputs.cpu().numpy())
    
    return predictions

# SMAPE calculation function
def calculate_smape(y_true, y_pred):
    """
    Calculate Symmetric Mean Absolute Percentage Error
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    numerator = np.abs(y_true - y_pred)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
    
    # Avoid division by zero
    mask = denominator != 0
    smape = np.mean(numerator[mask] / denominator[mask]) * 100
    
    return smape