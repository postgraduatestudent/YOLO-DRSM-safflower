import random
import numpy as np
import cv2
import os
import shutil
from pathlib import Path
from PIL import Image, ImageEnhance
import argparse

# ===================== Global fixed random seed (SEED = 13, unified for all project scripts) =====================
SEED = 13
random.seed(SEED)
np.random.seed(SEED)

def set_global_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
set_global_seed(SEED)

def split_raw_dataset(raw_img_root, raw_label_root, output_root, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1):
    """
    Step 1: Split raw dataset into train / val / test subsets
    :param raw_img_root: Folder path of all original images
    :param raw_label_root: Folder path of raw YOLO-format txt annotations
    :param output_root: Root directory to save split desensitized dataset
    """
    raw_img_dir = Path(raw_img_root)
    raw_label_dir = Path(raw_label_root)
    if not raw_img_dir.exists() or not raw_label_dir.exists():
        raise FileNotFoundError("Raw image or label folder not found, please check input path")

    # Collect all images, shuffle with fixed seed for reproducible split
    img_list = sorted(list(raw_img_dir.glob("*.jpg")) + list(raw_img_dir.glob("*.png")))
    random.shuffle(img_list)
    total_num = len(img_list)
    train_end = int(total_num * train_ratio)
    val_end = train_end + int(total_num * val_ratio)

    split_dict = {
        "train": img_list[:train_end],
        "val": img_list[train_end:val_end],
        "test": img_list[val_end:]
    }

    # Build standard YOLO dataset folder structure
    for split_name in ["train", "val", "test"]:
        (Path(output_root)/split_name/"images").mkdir(parents=True, exist_ok=True)
        (Path(output_root)/split_name/"labels").mkdir(parents=True, exist_ok=True)

    split_count = {"train":0, "val":0, "test":0}
    for split_name, img_paths in split_dict.items():
        for img_path in img_paths:
            split_count[split_name] += 1
            # Copy original image
            dst_img = Path(output_root)/split_name/"images"/img_path.name
            shutil.copy(img_path, dst_img)
            # Copy corresponding annotation file
            label_path = raw_label_dir / f"{img_path.stem}.txt"
            if label_path.exists():
                dst_label = Path(output_root)/split_name/"labels"/label_path.name
                shutil.copy(label_path, dst_label)

    # Generate dataset split log for experimental reproduction
    log_txt = Path(output_root)/"dataset_split_info.txt"
    log_content = f"""
==================== Dataset Split Log (Fixed Random Seed = {SEED}) ====================
Split ratio: train = {train_ratio}, val = {val_ratio}, test = {test_ratio}
Total raw samples = {total_num}
Train subset samples = {split_count['train']}
Validation subset samples = {split_count['val']}
Test subset samples = {split_count['test']}
Split rule: Offline shuffle with fixed seed = 13, split results are fully reproducible
========================================================================================
"""
    with open(log_txt, "w", encoding="utf-8") as f:
        f.write(log_content)
    print(f"Dataset split completed ✅ Split log saved at: {log_txt}")
    return Path(output_root)/"train"

def add_gaussian_noise(img):
    """Gaussian noise augmentation"""
    h, w, c = img.shape
    mean = 0
    var = random.uniform(5, 25)
    sigma = var ** 0.5
    gauss = np.random.normal(mean, sigma, (h, w, c)).astype(np.int16)
    noisy_img = np.clip(img.astype(np.int16) + gauss, 0, 255).astype(np.uint8)
    return noisy_img

def add_impulse_noise(img):
    """Impulse salt-and-pepper noise augmentation"""
    h, w, c = img.shape
    s_vs_p = 0.5
    amount = random.uniform(0.005, 0.02)
    out = img.copy()
    # Salt noise (white dots)
    num_salt = int(np.ceil(amount * h * w * s_vs_p))
    coords = [np.random.randint(0, i - 1, num_salt) for i in (h, w)]
    out[coords[0], coords[1], :] = 255
    # Pepper noise (black dots)
    num_pepper = int(np.ceil(amount * h * w * (1 - s_vs_p)))
    coords = [np.random.randint(0, i - 1, num_pepper) for i in (h, w)]
    out[coords[0], coords[1], :] = 0
    return out

def affine_transform(img, label_lines):
    """Affine transformation (rotation + scaling + translation) with synchronized label correction"""
    h, w = img.shape[:2]
    # Random transformation parameters
    rotate_angle = random.uniform(-10, 10)
    scale = random.uniform(0.85, 1.15)
    tx = random.uniform(-w*0.08, w*0.08)
    ty = random.uniform(-h*0.08, h*0.08)

    # Build affine transformation matrix
    rot_mat = cv2.getRotationMatrix2D((w/2, h/2), rotate_angle, scale)
    rot_mat[0, 2] += tx
    rot_mat[1, 2] += ty
    aug_img = cv2.warpAffine(img, rot_mat, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))

    # Correct bounding box coordinates after transformation
    new_labels = []
    for line in label_lines:
        cls, x_norm, y_norm, w_norm, h_norm = line.strip().split()
        xc = float(x_norm) * w
        yc = float(y_norm) * h
        bw = float(w_norm) * w
        bh = float(h_norm) * h
        # Four corners of bounding box
        pts = np.array([
            [xc - bw/2, yc - bh/2],
            [xc + bw/2, yc - bh/2],
            [xc + bw/2, yc + bh/2],
            [xc - bw/2, yc + bh/2]
        ], dtype=np.float32)
        # Transform all box vertices
        pts_rot = cv2.transform(pts.reshape(-1,1,2), rot_mat).reshape(-1,2)
        # Calculate new box boundary
        x_min, y_min = pts_rot.min(axis=0)
        x_max, y_max = pts_rot.max(axis=0)
        # Re-normalize coordinates to range [0, 1]
        new_xc = ((x_min + x_max) / 2) / w
        new_yc = ((y_min + y_max) / 2) / h
        new_w = (x_max - x_min) / w
        new_h = (y_max - y_min) / h
        # Filter out out-of-bound boxes
        if 0<new_xc<1 and 0<new_yc<1 and 0<new_w<1 and 0<new_h<1:
            new_labels.append(f"{cls} {new_xc:.6f} {new_yc:.6f} {new_w:.6f} {new_h:.6f}")
    return aug_img, new_labels

def augment_single_image(img, label_lines, aug_times=4):
    """Apply 5 predefined augmentation strategies to single raw image: brightness, saturation, affine transform, Gaussian noise, impulse noise"""
    aug_img_list = []
    aug_label_list = []
    h, w = img.shape[:2]

    for _ in range(aug_times):
        aug_img = img.copy()
        aug_labels = [line.strip() for line in label_lines]

        # 1. Brightness adjustment
        pil_img = Image.fromarray(cv2.cvtColor(aug_img, cv2.COLOR_BGR2RGB))
        brightness_factor = random.uniform(0.55, 1.45)
        pil_img = ImageEnhance.Brightness(pil_img).enhance(brightness_factor)

        # 2. Saturation adjustment
        saturation_factor = random.uniform(0.6, 1.5)
        pil_img = ImageEnhance.Color(pil_img).enhance(saturation_factor)
        aug_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        # 3. Affine transformation (rotation + scale + shift, labels corrected synchronously)
        aug_img, aug_labels = affine_transform(aug_img, aug_labels)
        if len(aug_labels) == 0:
            continue  # Skip this augmented sample if all boxes are out of bounds

        # 4. Add Gaussian noise with 50% probability
        if random.random() > 0.5:
            aug_img = add_gaussian_noise(aug_img)

        # 5. Add impulse salt-and-pepper noise with 30% probability
        if random.random() > 0.7:
            aug_img = add_impulse_noise(aug_img)

        aug_img_list.append(aug_img)
        aug_label_list.append(aug_labels)
    return aug_img_list, aug_label_list

def offline_augment_train_set(train_root, aug_times=4):
    """Offline augmentation only for train subset, val/test subsets remain raw without augmentation"""
    train_img_dir = Path(train_root)/"images"
    train_label_dir = Path(train_root)/"labels"
    aug_count = 0

    img_paths = list(train_img_dir.glob("*.jpg")) + list(train_img_dir.glob("*.png"))
    print(f"[INFO] Starting offline augmentation for training set, {aug_times} augmented samples generated per raw image")

    for img_path in img_paths:
        img = cv2.imread(str(img_path))
        label_path = train_label_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            continue
        with open(label_path, "r", encoding="utf-8") as f:
            label_lines = f.readlines()

        aug_imgs, aug_labels = augment_single_image(img, label_lines, aug_times=aug_times)
        for idx, (aug_img, aug_label) in enumerate(zip(aug_imgs, aug_labels)):
            aug_count += 1
            save_name = f"{img_path.stem}_aug{idx}"
            # Save augmented image
            cv2.imwrite(str(train_img_dir / f"{save_name}.jpg"), aug_img)
            # Save matched augmented annotation
            with open(train_label_dir / f"{save_name}.txt", "w", encoding="utf-8") as f:
                f.write("\n".join(aug_label))

    # Generate full augmentation log for paper reproduction
    aug_log = Path(train_root)/"augment_info.txt"
    aug_log_content = f"""
==================== Offline Data Augmentation Log (SEED = {SEED}) ====================
Augmented samples generated per raw image = {aug_times}
Total new augmented samples generated in this run = {aug_count}
Five augmentation strategies adopted:
1. Random brightness adjustment: brightness factor range [0.55, 1.45]
2. Random saturation adjustment: saturation factor range [0.6, 1.5]
3. Affine transformation: rotation (-10° ~ 10°) + scaling (0.85 ~ 1.15) + translation (±8% image size), YOLO labels corrected synchronously
4. Gaussian noise: applied with 50% probability, variance range [5, 25]
5. Impulse salt-and-pepper noise: applied with 30% probability, noise ratio range [0.005, 0.02]
Note: Augmentation is only performed on train subset. Val and test subsets retain original raw images to avoid biased evaluation metrics.
======================================================================================
"""
    with open(aug_log, "w", encoding="utf-8") as f:
        f.write(aug_log_content)
    print(f"Offline augmentation for training set completed ✅ Total new augmented samples = {aug_count}, augmentation log saved at: {aug_log}")

def parse_opt():
    parser = argparse.ArgumentParser(description="YOLO-DRSM dataset preprocessing tool: split raw dataset first, then apply 5 predefined offline augmentation strategies")
    # Raw unsplit dataset path
    parser.add_argument("--raw-img", type=str, default=r"D:\AYOLO11\YOLO11\safflower\images", help="Folder of all original raw images")
    parser.add_argument("--raw-label", type=str, default=r"D:\AYOLO11\YOLO11\safflower\labels", help="Folder of raw YOLO-format txt annotations")
    # Output desensitized dataset path
    parser.add_argument("--output-root", type=str, default=r"D:\AYOLO11\YOLO11\datasets\desensitized_subset", help="Root directory for split & augmented desensitized dataset")
    parser.add_argument("--aug-times", type=int, default=4, help="Number of augmented samples generated per raw image")
    # Dataset split ratio
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Proportion of training subset")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Proportion of validation subset")
    parser.add_argument("--test-ratio", type=float, default=0.1, help="Proportion of test subset")
    opt = parser.parse_args()
    return opt

if __name__ == "__main__":
    opt = parse_opt()
    # Step 1: Split raw dataset into train / val / test
    train_folder = split_raw_dataset(
        raw_img_root=opt.raw_img,
        raw_label_root=opt.raw_label,
        output_root=opt.output_root,
        train_ratio=opt.train_ratio,
        val_ratio=opt.val_ratio,
        test_ratio=opt.test_ratio
    )
    # Step 2: Apply offline augmentation only to training subset
    offline_augment_train_set(train_root=train_folder, aug_times=opt.aug_times)
    print("\nDataset splitting & offline augmentation pipeline finished, desensitized subset generated completely!")