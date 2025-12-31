import argparse
import os
import sys

def main():
    parser = argparse.ArgumentParser(description='Smart Product Pricing Challenge Solution')
    parser.add_argument('--mode', choices=['train', 'predict', 'sample'], 
                        default='sample', help='Mode of operation')
    parser.add_argument('--epochs', type=int, default=5, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for training')
    
    args = parser.parse_args()
    
    if args.mode == 'train':
        print("Starting training process...")
        # Add path to import from src
        sys.path.append('src')
        from train import main as train_main
        train_main()
        
    elif args.mode == 'predict':
        print("Starting prediction process...")
        # Add path to import from src
        sys.path.append('src')
        from predict import main as predict_main
        predict_main()
        
    elif args.mode == 'sample':
        print("Generating sample predictions...")
        import sample_code
        sample_code.generate_sample_predictions()
        
    print("Process completed successfully!")

if __name__ == "__main__":
    main()