import argparse
import yaml
import torch
import numpy as np
import pandas as pd
from pathlib import Path

from model import EXACT_EIC_Net
from utils.seed import set_global_seed
from utils.data_loader import load_classification_data, load_regression_data, create_data_loaders

def test_new_data(config_path, csv_path, output_path=None):
    """Test New Data"""
    print("=== TESTING NEW DATA ===")
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    model_save_path = config['model_save_path']
    if not Path(model_save_path).exists():
        print(f"Error: Model file not found at {model_save_path}")
        print("Please train the model first.")
        return
    
    set_global_seed(config['random_seed'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"Loading data from: {csv_path}")
    try:
        df = pd.read_csv(csv_path)
        print(f"Data shape: {df.shape}")
    except Exception as e:
        print(f"Error loading CSV file: {e}")
        return

    if config['task_type'] == 'classification':
        _, _, _, _, feature_names = load_classification_data(config)
    else:
        _, _, _, _, feature_names = load_regression_data(config)
    
    feature_names = feature_names[:-1]  # remove 'score'
    
    # Check if input csv contains all features
    missing_features = set(feature_names) - set(df.columns)
    if missing_features:
        print(f"Error: CSV file missing required features: {missing_features}")
        print(f"Required features: {feature_names}")
        return

    X_new = df[feature_names].values
    print(f"Feature data shape: {X_new.shape}")

    model = EXACT_EIC_Net(
        task_type=config['task_type'],
        dropout_1=config.get('dropout_1', True),
        dropout_2=config.get('dropout_2', True),
        dropout_rate=config.get('dropout_rate', 0.1)
    ).to(device)
    
    model.load_state_dict(torch.load(model_save_path, map_location=device), strict=False)
    model.eval()

    print("Making predictions...")
    predictions = []
    
    with torch.no_grad():
        X_tensor = torch.tensor(X_new, dtype=torch.float32).to(device)
        outputs = model(X_tensor)
        
        if config['task_type'] == 'classification':
            # Classification: Output prob and class
            probabilities = outputs.cpu().numpy()
            classes = (probabilities >= 0.5).astype(int)
            predictions = list(zip(probabilities, classes))
        else:
            # Regression: Output quality score
            predictions = outputs.cpu().numpy().flatten()

    result_df = df.copy()
    if config['task_type'] == 'classification':
        result_df['prediction_prob'] = [p[0] for p in predictions]
        result_df['prediction_class'] = [p[1] for p in predictions]
    else:
        result_df['prediction_score'] = predictions

    if output_path is None:
        output_path = f"results/predictions_{config['task_type']}.csv"
    
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output_path, index=False)
    
    print(f"Predictions saved to: {output_path}")
    
    # Print result summary
    print("\n=== PREDICTION SUMMARY ===")
    if config['task_type'] == 'classification':
        predicted_classes = np.array([p[1] for p in predictions])
        unique, counts = np.unique(predicted_classes, return_counts=True)
        class_counts = dict(zip(unique, counts))
        print(f"Class 0 predictions: {class_counts.get(0, 0)}")
        print(f"Class 1 predictions: {class_counts.get(1, 0)}")
    else:
        print(f"Prediction range: {predictions.min():.3f} - {predictions.max():.3f}")
        print(f"Mean prediction: {predictions.mean():.3f}")
    
    return result_df

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test EXACT-EIC model on new data')
    parser.add_argument('--config', type=str, required=True, help='Configuration file')
    parser.add_argument('--csv', type=str, required=True, help='CSV file containing new data')
    parser.add_argument('--output', type=str, help='Output CSV file path')
    
    args = parser.parse_args()
    
    test_new_data(args.config, args.csv, args.output)