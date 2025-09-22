import torch
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, confusion_matrix, classification_report,
    mean_squared_error, mean_absolute_error, r2_score
)

def evaluate_classification(model, test_loader):
    """Evaluate classification model"""
    model.eval()
    y_true = []
    y_pred = []
    y_probs = []
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            outputs = model(inputs)
            probabilities = outputs.squeeze()
            
            predicted = (probabilities > 0.5).int()
            
            y_true.extend(labels.cpu().numpy().astype(int))
            y_pred.extend(predicted.cpu().numpy().astype(int))
            y_probs.extend(probabilities.cpu().numpy())

    y_true = np.array(y_true, dtype=int)
    y_pred = np.array(y_pred, dtype=int)
    y_probs = np.array(y_probs)

    print("Classification Report:")
    print("=" * 60)
    report_str = classification_report(y_true, y_pred, digits=4)
    print(report_str)

    accuracy = accuracy_score(y_true, y_pred)
    print(f"Accuracy: {accuracy:.4f}")

    try:
        auc = roc_auc_score(y_true, y_probs)
        print(f"AUC:      {auc:.4f}")
    except Exception as e:
        print(f"AUC:      Cannot calculate ({str(e)})")
        auc = float('nan')

    cm = confusion_matrix(y_true, y_pred)
    print(f"\nConfusion Matrix:")
    print(cm)
    
    if cm.size == 4:
        tn, fp, fn, tp = cm.ravel()
        print(f"TN: {tn}, FP: {fp}")
        print(f"FN: {fn}, TP: {tp}")
    
    print("=" * 60)
    
    return {
        'accuracy': accuracy,
        'auc': auc,
        'confusion_matrix': cm.tolist(),
        'y_true': y_true.tolist(),
        'y_pred': y_pred.tolist(),
        'y_probs': y_probs.tolist(),
        'classification_report': report_str
    }

def evaluate_regression(model, test_loader):
    """Evaluate regression model"""
    model.eval()
    y_true = []
    y_pred = []
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            outputs = model(inputs)
            predictions = outputs.squeeze()
            
            y_true.extend(labels.squeeze().cpu().numpy())
            y_pred.extend(predictions.cpu().numpy())
    
    # Multiplying by 10 is more intuitive
    y_true = np.array(y_true) * 10
    y_pred = np.array(y_pred) * 10
    
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    print("\nRegression Metrics:")
    print("=" * 50)
    print(f"MSE:      {mse:.4f}")
    print(f"RMSE:     {rmse:.4f}")
    print(f"MAE:      {mae:.4f}")
    print(f"R² Score: {r2:.4f}")
    
    # Turn into bi-classification of high- and low- quality EIC
    bi_theta = 8.5
    y_pred_bi = np.where(y_pred >= bi_theta, 1, 0)
    y_true_bi = np.where(y_true >= bi_theta, 1, 0)
    
    bi_accuracy = accuracy_score(y_true_bi, y_pred_bi)
    bi_cm = confusion_matrix(y_true_bi, y_pred_bi)
    
    print(f"\nBinary Classification (θ={bi_theta}):")
    print(f"Accuracy: {bi_accuracy:.4f}")
    
    if bi_cm.size == 4:
        tn, fp, fn, tp = bi_cm.ravel()
        print(f"TN: {tn}, FP: {fp}")
        print(f"FN: {fn}, TP: {tp}")
    else:
        print(f"Confusion Matrix: {bi_cm}")
    
    print("=" * 50)
    
    return {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'r2_score': r2,
        'binary_accuracy': bi_accuracy,
        'binary_confusion_matrix': bi_cm.tolist(),
        'y_true': y_true.tolist(),
        'y_pred': y_pred.tolist(),
        'y_true_binary': y_true_bi.tolist(),
        'y_pred_binary': y_pred_bi.tolist()
    }
