import argparse
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
import matplotlib.pyplot as plt

from model import EXACT_EIC_Net
from utils.data_loader import load_classification_data, load_regression_data, create_data_loaders
from utils.model_evaluation import evaluate_classification, evaluate_regression
from utils.seed import set_global_seed
from torch.optim.lr_scheduler import CosineAnnealingLR

def create_scheduler(optimizer, config):
    """Create learning rate scheduler"""
    if not config.get('use_lr_scheduler', False):
        return None
    
    scheduler_type = config.get('scheduler_type', 'CosineAnnealingLR')
    scheduler_params = config.get('scheduler_params', {})
    
    if scheduler_type == 'CosineAnnealingLR':
        return CosineAnnealingLR(optimizer, **scheduler_params)
    else:
        # Scalable scheduler type
        return None

def train_model(config_path):
    """Main training function"""
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    set_global_seed(config['random_seed'])
    
    if config['task_type'] == 'classification':
        X_train, y_train, X_test, y_test, feature_names = load_classification_data(config)
    else:
        X_train, y_train, X_test, y_test, feature_names = load_regression_data(config)
    
    train_loader, test_loader = create_data_loaders(X_train, y_train, X_test, y_test, config)
    
    # Initialize model
    model = EXACT_EIC_Net(
        task_type=config['task_type'],
        dropout_1=config.get('dropout_1', True),
        dropout_2=config.get('dropout_2', True),
        dropout_rate=config.get('dropout_rate', 0.1)
    )
    
    # Define loss function based on task type
    if config['task_type'] == 'classification':
        criterion = nn.BCELoss()
    else:
        criterion = nn.MSELoss()
    
    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])
    scheduler = create_scheduler(optimizer, config)
    
    # Training loop
    train_loss_history = []
    model.train()    
    for epoch in range(config['num_epochs']):
        running_loss = 0.0
        batch_count = 0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs, labels
            optimizer.zero_grad()
            outputs = model(inputs)
            
            if config['task_type'] == 'classification':
                loss = criterion(outputs.squeeze(), labels)
            else:
                loss = criterion(outputs, labels)
                # print(f"DEBUG: {outputs, labels}")
            
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            batch_count += 1
        # Update learning rate scheduler
        if scheduler:
            scheduler.step()

        epoch_loss = running_loss / batch_count
        train_loss_history.append(epoch_loss)

        if (epoch + 1) % 100 == 0:
            print(f"Epoch {epoch + 1}/{config['num_epochs']}, Loss: {epoch_loss:.4f}")
    
    # Save the trained model and loss curve
    Path(config['model_save_path']).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), config['model_save_path'])
    
    plt.plot(range(len(train_loss_history)), train_loss_history)
    plt.grid(axis="y", alpha=0.8)
    plt.ylabel('loss')
    plt.title(f'Training loss of MLP {config["task_type"]}')
    plt.savefig(f"results/mlp_{config['task_type']}_loss.png")
    plt.close()
    
    print(f"Training completed. Model saved to {config['model_save_path']}")

    print("\nEvaluating model on test set...")    
    evaluate_model(config_path)

def evaluate_model(config_path):
    """Evaluate a trained model"""
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Check if model exists
    model_save_path = config['model_save_path']
    if not Path(model_save_path).exists():
        print(f"Error: Model file not found at {model_save_path}")
        print("Please train the model first.")
        return
    
    set_global_seed(config['random_seed'])

    if config['task_type'] == 'classification':
        X_train, y_train, X_test, y_test, feature_names = load_classification_data(config)
    else:
        X_train, y_train, X_test, y_test, feature_names, scale_factor = load_regression_data(config)
    
    train_loader, test_loader = create_data_loaders(X_train, y_train, X_test, y_test, config)
    
    # Load trained model
    model = EXACT_EIC_Net(task_type=config['task_type'])
    model.load_state_dict(torch.load(model_save_path), strict=False)
    model.eval()
    
    print(f"Loaded model from {model_save_path}")
    print(f"Evaluating on {len(test_loader.dataset)} test samples...")
    
    # Evaluation
    if config['task_type'] == 'classification':
        metrics = evaluate_classification(model, test_loader)
    else:
        metrics = evaluate_regression(model, test_loader)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train or Evaluate EXACT-EIC model')
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train the model')
    train_parser.add_argument('--config', type=str, required=True, help='Path to configuration YAML file')
    
    # Evaluate command
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate a trained model')
    eval_parser.add_argument('--config', type=str, required=True, help='Path to configuration YAML file')
    
    args = parser.parse_args()
    
    if args.command == 'train':
        train_model(args.config)
    elif args.command == 'evaluate':
        evaluate_model(args.config)
    else:
        parser.print_help()