import sys
import argparse
import random
import numpy as np
import torch
import time
from pathlib import Path

# Project root path config
BASE_DIR = Path(__file__).resolve().parent
YOLO_PROJECT = Path(r"D:\AYOLO11\YOLO11")
sys.path.insert(0, str(YOLO_PROJECT))
sys.path.insert(0, str(YOLO_PROJECT / "ultralytics"))

# Fixed random seed for full experimental reproducibility
SEED = 13

def set_global_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_global_seed(SEED)

from ultralytics import YOLO

def run_model_fps_test(weight_path, test_img_dir, imgsz=640, warmup_times=30, test_times=100):
    """
    Measure average inference latency and FPS of YOLO-DRSM model
    :param weight_path: Path of .pt PyTorch weight or exported .engine TensorRT file
    :param test_img_dir: Test images folder path
    :param imgsz: Model input resolution BCHW
    :param warmup_times: GPU warm-up cycles to eliminate initialization delay
    :param test_times: Formal inference cycles for average speed calculation
    :return: average FPS, average single-frame inference latency (ms)
    """
    weight_file = Path(weight_path)
    if not weight_file.exists():
        raise FileNotFoundError(f"Model weight file not found: {weight_path}")
    test_dir = Path(test_img_dir)
    if not test_dir.exists():
        raise FileNotFoundError(f"Test image folder not found: {test_img_dir}")

    model = YOLO(weight_path)
    print(f"[INFO] Load trained weight: {weight_path}, fixed random seed = {SEED}")
    print(f"[INFO] Starting GPU warm-up for {warmup_times} cycles to eliminate initialization latency...")

    # GPU warm-up inference
    for _ in range(warmup_times):
        model.predict(source=test_img_dir, imgsz=imgsz, conf=0.25, seed=SEED, verbose=False)

    # Formal timing measurement
    start_time = time.time()
    for _ in range(test_times):
        model.predict(source=test_img_dir, imgsz=imgsz, conf=0.25, seed=SEED, verbose=False)
    total_time = time.time() - start_time

    avg_cost_ms = (total_time / test_times) * 1000
    avg_fps = 1000 / avg_cost_ms

    print("=" * 60)
    print(f"Total test inference cycles = {test_times}")
    print(f"Total inference time = {total_time:.2f} s")
    print(f"Average single-frame latency = {avg_cost_ms:.2f} ms")
    print(f"Average inference FPS = {avg_fps:.2f}")
    print("=" * 60)
    return avg_fps, avg_cost_ms

def save_fps_report(save_path, weight_path, imgsz, warmup_times, test_times, avg_fps, avg_cost_ms):
    """Export standardized FPS test log for paper supplementary reproduction"""
    report = f"""
==================== YOLO-DRSM FPS Inference Test Report ====================
Fixed random seed for reproducibility = {SEED}
Model weight path = {weight_path}
Input image resolution = {imgsz} × {imgsz}
GPU warm-up cycles = {warmup_times}
Formal test inference cycles = {test_times}
-----------------------------------------------------------------------------
Average single-frame inference latency = {avg_cost_ms:.2f} ms
Average real-time inference FPS = {avg_fps:.2f}
=============================================================================
"""
    with open(save_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"FPS test report saved successfully to: {save_path}")

def parse_opt():
    parser = argparse.ArgumentParser(description="Real-time inference FPS measurement script for YOLO-DRSM safflower detection model")
    # Default path to exported FP16 TensorRT engine for paper experiment
    parser.add_argument("--weights", type=str, default=r"D:\AYOLO11\YOLO11\runs\train\exp64\weights\best.engine",
                        help="Path of PyTorch .pt weight or TensorRT .engine file")
    # Fix dataset path to standard desensitized subset
    parser.add_argument("--test-dir", type=str, default=r"D:\AYOLO11\YOLO11\datasets\desensitized_subset\test\images",
                        help="Folder path of test images for speed measurement")
    parser.add_argument("--imgsz", type=int, default=640, help="Model input resolution BCHW")
    parser.add_argument("--warmup", type=int, default=30, help="GPU warm-up inference cycles")
    parser.add_argument("--test-loop", type=int, default=100, help="Formal inference cycles for average FPS calculation")
    parser.add_argument("--save-log", type=str, default="./fps_test_report.txt", help="Output path of FPS test report")
    opt = parser.parse_args()
    return opt

if __name__ == "__main__":
    opt = parse_opt()
    avg_fps, avg_latency_ms = run_model_fps_test(
        weight_path=opt.weights,
        test_img_dir=opt.test_dir,
        imgsz=opt.imgsz,
        warmup_times=opt.warmup,
        test_times=opt.test_loop
    )
    save_fps_report(
        save_path=opt.save_log,
        weight_path=opt.weights,
        imgsz=opt.imgsz,
        warmup_times=opt.warmup,
        test_times=opt.test_loop,
        avg_fps=avg_fps,
        avg_cost_ms=avg_latency_ms
    )