import os
import random
import numpy as np
import torch

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# ========== Fix all random seeds for fully reproducible experiment ==========
SEED = 13  # Custom fixed random integer seed
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)  # For multi-GPU training
# Fix convolution algorithm to ensure deterministic calculation results
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    # Load custom YOLO-DRSM lightweight detection model configuration
    model = YOLO(r'D:\AYOLO11\YOLO11\improve_model\YOLO-DRSM.yaml')
    # Start training pipeline with fixed hyperparameters
    model.train(
        seed=SEED,  # Built-in ultralytics seed for data augmentation, shuffle and sampler
        data=r'D:\AYOLO11\YOLO11\desensitized_subset\data.yaml',
        cache=False,
        imgsz=640,
        epochs=100,
        single_cls=False,
        batch=8,
        close_mosaic=10,
        workers=4,
        device='0',
        optimizer='SGD',
        amp=True,
        project='runs/train',
        name='exp'
    )