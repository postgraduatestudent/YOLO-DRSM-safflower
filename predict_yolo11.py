import sys
import argparse
import random
import numpy as np
import torch
import yaml
from pathlib import Path


SEED = 13


def set_global_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_global_seed(SEED)

# Dynamically add local ultralytics to system path
BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR / "ultralytics"))

from ultralytics import YOLO


def load_config(yaml_path):
    """
    Load unified configuration file for YOLO-DRSM, with path existence verification
    :param yaml_path: Path of model/dataset yaml config
    :return: Parsed yaml dict
    """
    yaml_file = Path(yaml_path)
    if not yaml_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {yaml_path}")
    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def main(opt):
    # Check weight file existence before inference
    weight_file = Path(opt.weights)
    if not weight_file.exists():
        raise FileNotFoundError(f"Model weight file not found: {opt.weights}")

    # Load unified YOLO-DRSM configuration
    cfg = load_config(opt.cfg)
    imgsz = cfg.get("imgsz", 640)
    conf_thres = cfg.get("conf", 0.25)
    iou_thres = cfg.get("iou", 0.45)

    # Load model (support PyTorch .pt weight / TensorRT engine)
    model = YOLO(opt.weights)
    print(f"[INFO] Load trained weight: {opt.weights}, fixed random seed = {SEED}")
    model.info()

    # Batch inference, export standardized prediction files for paper reproduction
    model.predict(
        source=opt.test_dir,
        save=True,
        imgsz=imgsz,
        conf=conf_thres,
        iou=iou_thres,
        seed=SEED,
        save_txt=True,  # Export detection boxes as txt labels for metric calculation
        save_json=True,  # Export json prediction results for quantitative reproduction
        project="./predict_output",
        name="test_pred",
        exist_ok=True
    )
    print(f"[INFO] Inference finished, prediction results saved at ./predict_output/test_pred")


def parse_opt(known=False):
    parser = argparse.ArgumentParser(
        description="Standardized inference script for YOLO-DRSM safflower detection model")
    # Model weight: default path of trained best.pt
    parser.add_argument(
        '--weights',
        type=str,
        default=r"D:\AYOLO11\YOLO11\runs\train\exp64\weights\best.pt",
        help="Path of PyTorch weight (.pt) or TensorRT engine (.engine)"
    )
    # Model structure config yaml
    parser.add_argument(
        '--cfg',
        type=str,
        default=r"D:\AYOLO11\YOLO11\improve_model\YOLO-DRSM.yaml",
        help="Unified yaml config file for YOLO-DRSM model structure"
    )
    # Test image folder path
    parser.add_argument(
        '--test-dir',
        type=str,
        default=r"D:\AYOLO11\YOLO11\datasets\desensitized_subset\test\images",
        help="Folder path of test images for inference"
    )
    parser.add_argument('--artifact_alias', type=str, default='latest')

    opt = parser.parse_known_args()[0] if known else parser.parse_args()
    return opt


if __name__ == "__main__":
    opt = parse_opt()
    main(opt)