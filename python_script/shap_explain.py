import argparse
import yaml
import torch
import shap
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

from model import EXACT_EIC_Net
from utils.data_loader import load_classification_data, load_regression_data
from utils.seed import set_global_seed

def compute_shap_values(config_path):
    """Compute and save SHAP values"""
    
    print("=== SHAP VALUE COMPUTATION ===")
    
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    set_global_seed(config['random_seed'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load data and model
    if config['task_type'] == 'classification':
        X_train, y_train, X_test, y_test, feature_names = load_classification_data(config)
    else:
        X_train, y_train, X_test, y_test, feature_names = load_regression_data(config)
    
    feature_names = feature_names[:-1]  # Remove 'score'
    
    # Load model
    model = EXACT_EIC_Net(task_type=config['task_type']).to(device)
    model.load_state_dict(torch.load(config['model_save_path'], map_location=device), strict=False)
    model.eval()

    background_size = config.get('background_size', 100)
    test_sample_size = config.get('test_sample_size', 500)
    
    if config['task_type'] == 'classification':
        # Balanced sampling
        y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
        y_test_tensor = torch.tensor(y_test, dtype=torch.float32)
        background_0_idx = np.where(y_train_tensor == 0)[0]
        background_1_idx = np.where(y_train_tensor == 1)[0]
        test_0_idx = np.where(y_test_tensor == 0)[0]
        test_1_idx = np.where(y_test_tensor == 1)[0]
        
        # Ensure balanced sampling for both background and test
        background_sampled_0 = background_0_idx[np.random.permutation(len(background_0_idx))[:background_size//2]]
        background_sampled_1 = background_1_idx[np.random.permutation(len(background_1_idx))[:background_size//2]]
        test_sampled_0 = test_0_idx[np.random.permutation(len(test_0_idx))[:test_sample_size//2]]
        test_sampled_1 = test_1_idx[np.random.permutation(len(test_1_idx))[:test_sample_size//2]]
        
        background_class0 = X_train[background_sampled_0[:background_size//2]]
        background_class1 = X_train[background_sampled_1[:background_size//2]]
        test_samples_class0 = X_train[test_sampled_0[test_sample_size//2:]]
        test_samples_class1 = X_train[test_sampled_1[test_sample_size//2:]]

        # Concatenate samples
        background_data = np.concatenate([background_class0, background_class1])
        test_indices = np.concatenate([test_sampled_0, test_sampled_1])
        test_samples = X_test[test_indices]
        
    else:
        # Randomly sampling, the regression score distribution of training set is already balanced
        background_random_indices = torch.randperm(len(X_train))[:background_size]
        test_random_indices = torch.randperm(len(X_test))[:test_sample_size]
        background_data = X_train[background_random_indices]
        test_samples = X_test[test_random_indices]
    
    def model_predict(X):
        X_tensor = torch.tensor(X, dtype=torch.float32).to(device)
        with torch.no_grad():
            outputs = model(X_tensor)
            if config['task_type'] == 'classification':
                outputs = outputs.unsqueeze(1) if outputs.dim() == 1 else outputs
        return outputs.cpu().numpy()

    # Create SHAP explainer
    explainer = shap.KernelExplainer(model_predict, background_data)

    print("Computing SHAP values (this may take a while)...")
    shap_values = explainer.shap_values(test_samples)
    
    # Handle different SHAP value formats
    if config['task_type'] == 'classification' and isinstance(shap_values, list):
        shap_values = shap_values[1]  # Use class 1 SHAP values for binary classification
    
    if len(shap_values.shape) > 2:
        shap_values = shap_values.squeeze()
    shap_values = np.array(shap_values)

    # Save results with proper data structure
    save_path = config.get('shap_save_path', f'./shap_results/shap_values_{config["task_type"]}.pkl')
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    
    with open(save_path, 'wb') as f:
        pickle.dump({
            'shap_values': shap_values,
            'test_samples': test_samples,
            'background_data': background_data,
            'feature_names': feature_names,
            'task_type': config['task_type'],
            'config_path': config_path,
            'explainer_type': 'KernelExplainer'  # Added for consistency
        }, f, protocol=4)  # protocol 4 for large files
    
    print(f"SHAP values saved to {save_path}")
    print(f"Computed SHAP values for {len(test_samples)} samples")
    
    # Generate summary plot
    generate_summary_plot(shap_values, test_samples, feature_names, 
                         config['task_type'], save_path, config.get('max_display', 34))

def generate_summary_plot(shap_values, test_samples, feature_names, task_type, 
                         save_path, max_display=34):
    """Generate enhanced SHAP summary plot aligned with mlp_*.py style"""
    plt.figure(figsize=(12, 8))
    
    # Create summary plot
    shap.summary_plot(
        shap_values, 
        test_samples,
        feature_names=feature_names,
        plot_type="dot",
        max_display=max_display,  # Display top *N* features
        show=False,
        alpha=0.7
    )

    plt.title(f"SHAP Summary Plot - {task_type.capitalize()}", 
              fontsize=14, pad=20, fontweight='bold')
    plt.xlabel("SHAP Value (Impact on Model Output)", fontsize=12)
    plt.tight_layout()

    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='x', linestyle='--', alpha=0.3)
    
    plot_path = save_path.replace('.pkl', '_summary.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Summary plot saved to {plot_path}")

def explain_individual_samples(config_path, sample_indices=None, csv_path=None):
    """Explain individual samples"""
    print("=== INDIVIDUAL SAMPLE EXPLANATION ===")
    
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Load SHAP results
    shap_path = config.get('shap_save_path', f'./shap_results/shap_values_{config["task_type"]}.pkl')
    
    if not Path(shap_path).exists():
        print(f"Error: SHAP file not found at {shap_path}")
        print("Please run compute function first.")
        return
    
    with open(shap_path, 'rb') as f:
        shap_data = pickle.load(f)

    background_data = shap_data['background_data']
    feature_names = shap_data['feature_names']
    X_test = None

    if csv_path:
        # Load sample indices from CSV file
        df = pd.read_csv(csv_path)
        if all(col in df.columns for col in feature_names):
            # CSV contains features, use directly
            X_test_csv = df[feature_names].values
            print(f"Using feature data from CSV file: {csv_path}")

            if 'index' in df.columns:
                csv_indices = df['index'].tolist()
                sample_indices.extend(csv_indices)
            else:
                csv_indices = df.index.tolist()
                sample_indices.extend(csv_indices)
            
            X_test = X_test_csv
            print(f"Explain {len(csv_indices)} samples from CSV file with feature data")
            
        else:
            # CSV contains indices only, use test dataset
            if 'index' in df.columns:
                sample_indices = df['index'].tolist()
            else:
                sample_indices = df.index.tolist()
            print(f"Explain {len(sample_indices)} sample indices from CSV file")
    
    if not sample_indices:
        print("No samples specified for explanation.")
        return

    if X_test is None:
        if config['task_type'] == 'classification':
            _, _, X_test, _, _ = load_classification_data(config)
        else:
            _, _, X_test, _, _ = load_regression_data(config)

    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = EXACT_EIC_Net(task_type=config['task_type']).to(device)
    model.load_state_dict(torch.load(config['model_save_path'], map_location=device), strict=False)
    model.eval()

    def model_predict(X):
        X_tensor = torch.tensor(X, dtype=torch.float32).to(device)
        with torch.no_grad():
            outputs = model(X_tensor)
            if config['task_type'] == 'classification':
                outputs = outputs.unsqueeze(1) if outputs.dim() == 1 else outputs
        return outputs.cpu().numpy()
    
    # Restore SHAP explainer
    explainer = shap.KernelExplainer(model_predict, shap_data['background_data'])

    # Create output directory
    output_dir = Path('./shap_results/shap_explanations/')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Explain each sample
    explained_count = 0
    for i, sample_idx in enumerate(sample_indices):
        if sample_idx >= len(X_test):
            print(f"Warning: Sample index {sample_idx} out of range (max: {len(X_test)-1})")
            continue
        
        selected_sample = X_test[sample_idx].reshape(1, -1)
        prediction = model_predict(selected_sample)
        print(f"\nExplaining sample {i+1}/{len(sample_indices)} (Index: {sample_idx})")
        print(f"Model prediction: {prediction[0][0]:.4f}")

        shap_values = explainer.shap_values(selected_sample)
        shap_values = np.array(shap_values)

        if shap_values.ndim > 1:
            shap_values = np.squeeze(shap_values[0])  # (1, 34, 1) -> (34,)
        else:
            shap_values = np.squeeze(shap_values)  # (34, 1) -> (34,)
        
        print(f"\nExplaining sample {i+1}/{len(sample_indices)} (Original index: {sample_idx})")

        if config['task_type'] == 'classification':
            base_value = explainer.expected_value[0] if isinstance(explainer.expected_value, list) else explainer.expected_value
        else:
            base_value = explainer.expected_value

        explanation = shap.Explanation(
            values=shap_values,
            base_values=base_value,
            data=selected_sample[0],
            feature_names=feature_names
        )

        # Generate individual waterfall plot
        generate_individual_plot(explanation, config['task_type'], output_dir, sample_idx, prediction[0][0])
        explained_count += 1
    
    print(f"\nSuccessfully explained {explained_count} samples")

def generate_individual_plot(explanation, task_type, output_dir, sample_idx, prediction_value):
    """Generate individual sample SHAP explanation plot"""
    plt.figure(figsize=(12, 6))
    plt.rcParams['font.size'] = 12
    plt.rcParams['xtick.labelsize'] = 10
    plt.rcParams['ytick.labelsize'] = 10

    # Create waterfall plot with improved aesthetics
    plt.figure(figsize=(10, 8))
    shap.plots.waterfall(explanation, max_display=10, show=False)  # Set the number of displays
    plt.title(f"SHAP Waterfall for Sample {sample_idx}\nPrediction: {prediction_value:.4f}", fontsize=14)
    plt.tight_layout()
    waterfall_path = output_dir / f"shap_waterfall_{task_type}_sample_{sample_idx}.png"
    plt.savefig(waterfall_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Waterfall plot saved to {waterfall_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='SHAP Explanation for EXACT-EIC')
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Compute command
    compute_parser = subparsers.add_parser('compute', help='Compute SHAP values')
    compute_parser.add_argument('--config', type=str, required=True, 
                               help='Configuration file path')
    compute_parser.add_argument('--sample-size', type=int, default=500,
                               help='Number of samples for SHAP computation')
    
    # Explain command
    explain_parser = subparsers.add_parser('explain', help='Explain individual samples')
    explain_parser.add_argument('--config', type=str, required=True, 
                               help='Configuration file path')
    explain_parser.add_argument('--samples', type=int, nargs='+', 
                               help='Sample indices to explain')
    explain_parser.add_argument('--csv', type=str, 
                               help='CSV file containing sample indices')
    
    args = parser.parse_args()
    
    if args.command == 'compute':
        compute_shap_values(args.config)
    elif args.command == 'explain':
        explain_individual_samples(args.config, args.samples, args.csv)
    else:
        parser.print_help()