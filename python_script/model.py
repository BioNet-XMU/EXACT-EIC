import torch
import torch.nn as nn

class EXACT_EIC_Net(nn.Module):
    """
    A configurable MLP for both classification and regression tasks on EIC data.
    Architecture: input_layer -> 34 -> 32 -> 32 -> output_layer
    Supports configurable dropout layers.
    """

    def __init__(self, task_type='classification', dropout_1=True, dropout_2=True,dropout_rate=0.1):
        """
        Initialize the model.

        Args:
            task_type (str): 'classification' or 'regression'
            dropout_1 & dropout_2 (bool): Whether to use corresponding dropout layer
            dropout_rate (float): Dropout rate if dropout is enabled
        """
        super(EXACT_EIC_Net, self).__init__()
        self.task_type = task_type
        self.dropout_1 = dropout_1
        self.dropout_2 = dropout_2

        # Build layers dynamically based on configuration
        layers = []
        
        # Input to first hidden layer
        layers.append(nn.Linear(34, 32))
        layers.append(nn.ReLU())
        if dropout_1:
            layers.append(nn.Dropout(p=dropout_rate))
        
        # First to second hidden layer
        layers.append(nn.Linear(32, 32))
        layers.append(nn.ReLU())
        if dropout_2:
            layers.append(nn.Dropout(p=dropout_rate))
        
        # Output layer
        layers.append(nn.Linear(32, 1))
        
        self.layers = nn.Sequential(*layers)
        self.output_activation = nn.Sigmoid()

    def forward(self, x):
        x = self.layers(x)
        x = self.output_activation(x)
            
        return x

    def get_architecture_info(self):
        """
        Returns information about the model architecture.
        Useful for logging and verification.
        """
        return {
            'task_type': self.task_type,
            'dropout_1': self.dropout_1,
            'dropout_2': self.dropout_2,
            'dropout_rate': self.dropout_rate,
            'num_layers': len(list(self.layers)),
            'architecture': '34 -> 32 -> 32 -> 1'
        }

    def predict(self, x, threshold=0.5):
        """
        Convenience method for making predictions based on task type.
        For classification: returns probability of positive sample
        For regression: returns continuous values
        """
        with torch.no_grad():
            outputs = self.forward(x)
            
            if self.task_type == 'classification':
                return (outputs >= threshold).float()
            else:
                return outputs