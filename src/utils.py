import requests
import os
import time
from PIL import Image
from io import BytesIO
import pandas as pd

def download_images(df, image_dir='images', max_retries=3):
    """
    Download images from the dataframe
    
    Args:
        df: DataFrame with 'sample_id' and 'image_link' columns
        image_dir: Directory to save images
        max_retries: Maximum number of retries for downloading each image
    
    Returns:
        None
    """
    if not os.path.exists(image_dir):
        os.makedirs(image_dir)
    
    failed_downloads = []
    
    for idx, row in df.iterrows():
        sample_id = row['sample_id']
        image_url = row['image_link']
        
        # Skip if URL is empty
        if not image_url or pd.isna(image_url):
            continue
            
        image_path = os.path.join(image_dir, f"{sample_id}.jpg")
        
        # Skip if already downloaded
        if os.path.exists(image_path):
            continue
        
        # Try to download with retries
        for attempt in range(max_retries):
            try:
                response = requests.get(image_url, timeout=10)
                response.raise_for_status()
                
                # Check if the response contains an image
                if response.headers.get('content-type', '').startswith('image'):
                    img = Image.open(BytesIO(response.content))
                    img.save(image_path)
                    print(f"Downloaded image for sample_id: {sample_id}")
                    break
                else:
                    print(f"Invalid content type for sample_id: {sample_id}")
                    break
                    
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"Attempt {attempt + 1} failed for {sample_id}: {str(e)}")
                    time.sleep(2 ** attempt)  # Exponential backoff
                else:
                    print(f"Failed to download image for sample_id: {sample_id} after {max_retries} attempts")
                    failed_downloads.append(sample_id)
    
    print(f"Downloaded {len(df) - len(failed_downloads)} images out of {len(df)}")
    if failed_downloads:
        print(f"Failed downloads: {len(failed_downloads)}")
        
    return failed_downloads

def load_image_features(image_dir='images'):
    """
    Load preprocessed image features (placeholder function)
    
    Args:
        image_dir: Directory containing images
    
    Returns:
        Dictionary mapping sample_id to image features
    """
    # This is a placeholder - in practice, you would extract features using a CNN
    image_features = {}
    
    if os.path.exists(image_dir):
        for filename in os.listdir(image_dir):
            if filename.endswith('.jpg'):
                sample_id = filename.split('.')[0]
                # In practice, you would load and process the image here
                # For now, we'll just use a placeholder
                image_features[sample_id] = [0.0] * 2048  # ResNet50 feature size
    
    return image_features