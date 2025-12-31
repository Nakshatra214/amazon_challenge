import pandas as pd
import numpy as np

def generate_sample_predictions():
    """
    Sample code to generate predictions in the required format.
    This is a dummy implementation - replace with your actual model.
    """
    # Load test data
    test_df = pd.read_csv('student_resource/dataset/test.csv')
    
    # Generate dummy predictions (replace with your model predictions)
    np.random.seed(42)  # For reproducibility
    predictions = np.random.lognormal(mean=3, sigma=1, size=len(test_df))  # Log-normal distribution for prices
    
    # Create submission dataframe
    submission_df = pd.DataFrame({
        'sample_id': test_df['sample_id'],
        'price': predictions
    })
    
    # Save submission file
    submission_df.to_csv('test_out.csv', index=False)
    print("Sample predictions saved to test_out.csv")

if __name__ == "__main__":
    generate_sample_predictions()