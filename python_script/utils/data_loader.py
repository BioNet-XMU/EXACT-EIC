import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from config.features import feature_names
from .seed import set_global_seed

def load_classification_data(config):
    """Load classification data"""
    set_global_seed(config['random_seed'])
    
    train_data = pd.read_csv(config['train_data_path'])
    test_data = pd.read_csv(config['test_data_path'])
    
    train_data.columns = feature_names
    test_data.columns = feature_names
    
    X_train = train_data.iloc[:, :-1].values
    y_train = train_data.iloc[:, -1].apply(lambda x: 1 if x > 0 else 0).values
    X_test = test_data.iloc[:, :-1].values
    y_test = test_data.iloc[:, -1].values
    
    return X_train, y_train, X_test, y_test, feature_names

def load_regression_data(config):
    """Load regression data"""
    set_global_seed(config['random_seed'])
    
    train_data = pd.read_csv(config['train_data_path'])
    test_data = pd.read_csv(config['test_data_path'])
    
    train_data.columns = feature_names
    test_data.columns = feature_names
    
    # Filter out data with a score of 0
    train_data = train_data[train_data['score'] != 0]
    test_data = test_data[test_data['score'] != 0]
    
    X_train = train_data.iloc[:, :-1].values
    y_train = train_data.iloc[:, -1].values
    X_test = test_data.iloc[:, :-1].values
    y_test = test_data.iloc[:, -1].values
    
    return X_train, y_train, X_test, y_test, feature_names

def create_data_loaders(X_train, y_train, X_test, y_test, config):
    """Create DataLoader"""
    set_global_seed(config['random_seed'])
    
    if config['task_type'] == 'classification':
        X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
        y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
        X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
        y_test_tensor = torch.tensor(y_test, dtype=torch.float32)
    else:
        X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
        y_train_tensor = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
        X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
        y_test_tensor = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)

    batch_size = config['batch_size']    
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                             shuffle=True, worker_init_fn=lambda x: set_global_seed(config['random_seed']))
    test_loader = DataLoader(test_dataset, batch_size=batch_size, 
                            shuffle=False)
    
    return train_loader, test_loader