# EXACT-EIC: EXplainable Assessment of Chromatogram qualiTy for EICs

A machine learning framework for robust EIC evaluation in non-targeted LC-MS metabolomics.

## Project Structure

EXACT-EIC/  
├── data/ # Data examples  
├── matlab/ # Feature calculation  
├── models/ # Pretrained model checkpoints  
└── python_script/ # Executable scripts for training and explanation

## Installation

1. Clone this repository
2. ```cd EXACT-EIC```
3. Install dependencies:  
```pip install -r requirements.txt```

## Usage

### Create YAML configuration files in ```config/``` directory

Modify the YAML files in config/ to adjust:
- Hyperparameters (learning rate, dropout, etc.)
- Data paths
- Training duration
- SHAP configurations

Example:
``` yaml
# Training configuration for regression task
task_type: 'regression'
dropout_1: true  # Set to false to disable dropout
dropout_2: false
dropout_rate: 0.1

train_data_path: './data/regression_train_data.csv'
test_data_path: './data/regression_test_data.csv'
model_save_path: './models/model_regressor.pth'

background_size: 100
test_sample_size: 500
# shap_save_path:  # Auto save path in shap_explain.py

# Hyperparameters
use_lr_scheduler: true
scheduler_type: 'CosineAnnealingLR'
scheduler_params:
  T_max: 670
  eta_min: 0.005
learning_rate: 0.01
batch_size: 10000
num_epochs: 2000
test_size: 0.2

# Additional settings
random_seed: 42
```

### Training a Model

These commands will test the data specified in the configuration immediately after training.  
```python python_script/train.py train --config python_script/config/config_classifier.yaml```  
```python python_script/train.py train --config python_script/config/config_regressor.yaml```


### Evaluating a Regression Model

These commands allow you to load an existing model for evaluation or testing.  
```python python_script/train.py evaluate --config python_script/config/config_classifier.yaml```  
```python python_script/train.py evaluate --config python_script/config/config_regressor.yaml```  

### Testing on New Data
```python python_script/test.py --config python_script/config/config_classifier.yaml --csv data/new_data.csv --output results/my_predictions.csv```  
```python python_script/test.py --config python_script/config/config_regressor.yaml --csv data/new_data.csv --output results/my_predictions.csv```

### Generating SHAP Explanations and Summary Plot  

```python python_script/shap_explain.py compute --config python_script/config/config_classifier.yaml```  
```python python_script/shap_explain.py compute --config python_script/config/config_regressor.yaml```

### Using SHAP Explanation to Explain Individual Samples

Explain the testing data specified in *.yaml, use  ```--samples``` to assign indices:  
```python python_script/shap_explain.py explain --config python_script/config/config_classifier.yaml --samples 0 5 10```  
```python python_script/shap_explain.py explain --config python_script/config/config_regressor.yaml --samples 0 5 10```  

Specify a csv file to explain assign indices in the file if it contains indices only, or explain all samples in the file if it contains features:  
```python python_script/shap_explain.py explain --config python_script/config/config_classifier.yaml --csv data/samples_to_explain.csv```  
```python python_script/shap_explain.py explain --config python_script/config/config_regressor.yaml --csv data/samples_to_explain.csv```

## Model Architecture
The model uses a configurable MLP with architecture:
- Input layer: 34 features
- Hidden layers: 32 → 32 units with ReLU activation
- Output layer: 1 unit with Sigmoid activation

## Data Format
- Input CSV format should contain all required features + 'score' column
- Required features as definde in ```EXACT-EIC/python_script/config/features.py```:
``` text
SNR, CV, ABR, SYM, GS, TPAS, H2B, ZZ, dZZ, PCC,
SHAR, SKEW, KURT, RMS, SE, FFT.M, FFT.STD, WT.M, WT.STD, CCR,
DM, MOD, ENT, JAG, NT, SRA, DENT, ENT.S, UNI, UNI.S,
E, MEAN, MED, MAE
```

## Citation
If you use this code in your research, please cite our paper: []