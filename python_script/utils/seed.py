import random
import numpy as np
import torch
import os

def set_global_seed(seed=42):
    """Set global random seed to ensure reproduction"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # CuDNN (if GPU)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # envionment variables
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    print(f"Global seed set to: {seed}")