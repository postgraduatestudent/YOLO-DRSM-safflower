import argparse
import yaml
import torch
import sys
from pathlib import Path

# ===================== Critical Fix: Prioritize local customized ultralytics source code =====================
# Root directory of current script
BASE_DIR = Path(__file__).resolve().parent
# YOLO project folder storing customized ultralytics and custom modules
YOLO_PROJECT = Path(r"D:\AYOLO11\YOLO11")
# Insert project path to system path, load local custom network modules first
sys.path.insert(0, str(YOLO_PROJECT))
sys.path.insert(0, str(YOLO_PROJECT / "ultralytics"))

# -------------------------- Global fixed random seed (SEED=13, unified with training & inference scripts) --------------------------
SEED = 13

def set_global_seed(seed=SEED):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_global_seed(SEED)

# Import local YOLO with customized backbone modules
from ultralytics import YOLO
from ultralytics.utils import torch_utils

def load_yaml_config(yaml_path):
    """
    Load model structure configuration file YOLO-DRSM.yaml
    :param yaml_path: Path of model yaml config
    :return: Parsed yaml dictionary
    """
    yaml_file = Path(yaml_path)
    if not yaml_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {yaml_path}")
    with open(yaml_file, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg

def calculate_model_flops_params(weight_path, input_size=640):
    """
    Load trained weight and calculate model total parameters, trainable parameters, GFLOPs and total layers
    :param weight_path: Path of trained .pt weight
    :param input_size: Input image resolution
    :return: total_params(M), trainable_params(M), GFLOPs, total_layers
    """
    weight_file = Path(weight_path)
    if not weight_file.exists():
        raise FileNotFoundError(f"Model weight file not found: {weight_path}")

    model = YOLO(weight_path).model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    # Construct dummy input tensor for computation statistics
    dummy_input = torch.randn(1, 3, input_size, input_size).to(device)
    # Get model statics from ultralytics built-in tool
    total_params, trainable_params, flops, layers = torch_utils.model_info(model, imgsz=input_size)
    return total_params, trainable_params, flops, layers

def save_param_report(save_path, cfg, total_params, trainable_params, flops, layers, weight_path):
    """Export full model statistics report including yaml config for paper reproduction archive"""
    report_content = f"""
==================== YOLO-DRSM Full Model Statistics Report ====================
Fixed reproducible random seed = {SEED}
Trained weight file path = {weight_path}
Model input resolution = {cfg.get("imgsz", 640)}
Total network layers = {layers}
Total model parameters = {total_params:.2f} M
Trainable parameters = {trainable_params:.2f} M
Model computational cost FLOPs = {flops:.2f} GFLOPs

==================== Complete YOLO-DRSM Model YAML Configuration ====================
{yaml.dump(cfg, sort_keys=False, default_flow_style=False)}
==================================================================================
"""
    with open(save_path, "w", encoding="utf-8") as f:
        f.write(report_content)
    print(f"Model parameter report saved successfully to: {save_path}")

def parse_opt():
    parser = argparse.ArgumentParser(description="Statistics script for YOLO-DRSM: export yaml config, model parameter count and GFLOPs")
    # Default absolute local path for one-click execution
    parser.add_argument("--cfg", type=str, default=r"D:\AYOLO11\YOLO11\improve_model\YOLO-DRSM.yaml",
                        help="File path of YOLO-DRSM model structure yaml")
    parser.add_argument("--weights", type=str, default=r"D:\AYOLO11\YOLO11\runs\train\exp64\weights\best.pt",
                        help="Path of trained optimal checkpoint weight")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image resolution for model statistics")
    parser.add_argument("--save-report", type=str, default="./model_param_report.txt", help="Output path of model statistics report")
    opt = parser.parse_args()
    return opt

if __name__ == "__main__":
    opt = parse_opt()
    # Step 1: Load full model structure configuration
    cfg_data = load_yaml_config(opt.cfg)
    # Step 2: Calculate model parameters and computational FLOPs
    total_p, train_p, flop, layer_num = calculate_model_flops_params(opt.weights, input_size=opt.imgsz)
    # Step 3: Print core statistical indicators to console
    print("=" * 50)
    print(f"Total model parameters: {total_p:.2f} M")
    print(f"Trainable parameters: {train_p:.2f} M")
    print(f"Model GFLOPs: {flop:.2f} GFLOPs")
    print(f"Total network layers: {layer_num}")
    print("=" * 50)
    # Step 4: Export full statistics report to txt file
    save_param_report(
        save_path=opt.save_report,
        cfg=cfg_data,
        total_params=total_p,
        trainable_params=train_p,
        flops=flop,
        layers=layer_num,
        weight_path=opt.weights
    )