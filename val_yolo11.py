import os
import random
import numpy as np
import torch
import csv

# Fix DLL conflict
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# Fix all random seeds for reproducible evaluation
SEED = 13
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

def run_evaluation(model_path, data_yaml, save_result_csv="./eval_result.csv"):
    """
    Evaluate YOLO-DRSM model and export full detection metrics to CSV for paper reproduction
    :param model_path: Path of trained best.pt weight
    :param data_yaml: Dataset configuration yaml path
    :param save_result_csv: Output csv path for evaluation metrics
    :return: Ultralytics val results object
    """
    # Load trained PyTorch model
    model = YOLO(model_path)

    # Fixed evaluation hyperparameters consistent with training
    results = model.val(
        data=data_yaml,
        imgsz=640,
        conf=0.25,
        iou=0.45,
        seed=SEED,
        save_json=True,
        save_txt=True,
        deterministic=True
    )

    # Extract complete paper required metrics
    map50 = results.box.map50
    map50_95 = results.box.map
    precision = results.box.p
    recall = results.box.r
    f1_score = results.box.f1

    # Write metrics to csv file (header + one row result)
    with open(save_result_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["mAP50", "mAP50-95", "Precision", "Recall", "F1"])
        writer.writerow([map50, map50_95, precision, recall, f1_score])

    print("=" * 60)
    print("Evaluation finished, all metrics saved to:", save_result_csv)
    print(f"mAP@0.5      = {map50:.4f}")
    print(f"mAP@0.5:0.95 = {map50_95:.4f}")
    print(f"Precision    = {precision:.4f}")
    print(f"Recall       = {recall:.4f}")
    print(f"F1 Score     = {f1_score:.4f}")
    print("=" * 60)
    return results

if __name__ == "__main__":
    # Use forward slash to avoid Windows escape character error
    weight_path = r"D:/AYOLO11/YOLO11/runs/train/exp64/weights/best.pt"
    dataset_yaml = r"D:/AYOLO11/YOLO11/datasets/desensitized_subset/data.yaml"
    run_evaluation(model_path=weight_path, data_yaml=dataset_yaml)