"""
Q7. Cat vs. Dog Classification (Pre-trained Model)

✅ Uses ImageNet pre-trained EfficientNet-B0 to classify cat vs dog images
✅ Generates a CSV report of predictions
✅ Collects misclassified dog images for analysis
✅ GitHub-friendly structure with relative paths
"""

import os
import shutil
import csv
from pathlib import Path
from PIL import Image
import torch
from torchvision import models

# -------------------------
# CONFIGURATION
# -------------------------
BASE_DIR = Path(__file__).parent.parent  # points to assignment_part_b
IMAGE_FOLDER = BASE_DIR / "data/cat_dog/images"
RESULT_DIR = BASE_DIR / "result/Q7"
OUT_CSV = RESULT_DIR / "Q7_report.csv"
MIS_TXT = RESULT_DIR / "Q7_misleading.txt"
MIS_IMG_DIR = RESULT_DIR / "misleading_images"

# -------------------------
# DEVICE & MODEL SETUP
# -------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Load pre-trained EfficientNet-B0 model
weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
model = models.efficientnet_b0(weights=weights).to(device).eval()
categories = weights.meta["categories"]

# Preprocessing from weights
transform = weights.transforms()


# -------------------------
# HELPER FUNCTIONS
# -------------------------
def predict(img_path: Path):
    """Predict label and probability for a given image."""
    img = Image.open(img_path).convert("RGB")
    x = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(x)
        prob = torch.nn.functional.softmax(out[0], dim=0)
        top1_prob, top1_idx = torch.max(prob, dim=0)
    return categories[int(top1_idx.item())], float(top1_prob), int(top1_idx.item())


def is_dog_index(idx: int) -> bool:
    """Check if ImageNet class index corresponds to a dog (151-268)."""
    return 151 <= idx <= 268


def save_results_csv(results: list, out_csv: Path):
    """Save predictions to CSV."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "prediction", "probability"])
        writer.writerows(results)
    print(f"✅ Report saved at: {out_csv}")


def save_misleading(misleading: list, txt_path: Path, img_dir: Path, image_folder: Path):
    """Save misclassified dog images info and copy images."""
    if not misleading:
        print("No misleading images found (all predicted as dogs).")
        return

    # Save text list
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("Misleading images (predicted as non-dog):\n")
        for fname, label, prob in misleading:
            f.write(f"{fname} -> {label} ({prob*100:.2f}%)\n")
    print(f"✅ Misleading list saved at: {txt_path}")

    # Copy misclassified images
    img_dir.mkdir(parents=True, exist_ok=True)
    for fname, _, _ in misleading:
        src = image_folder / fname
        dst = img_dir / fname
        try:
            shutil.copy2(src, dst)
        except Exception as e:
            print(f"⚠️ Warning: failed to copy {fname} -> {e}")
    print(f"✅ Misclassified images copied to: {img_dir}")


# -------------------------
# MAIN EXECUTION
# -------------------------
def main():
    files = [f for f in IMAGE_FOLDER.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png")]
    print(f"Found {len(files)} images\n")

    results = []
    misleading = []

    for file_path in files:
        label, prob, idx = predict(file_path)
        print(f"{file_path.name} | Pred={label} ({prob*100:.1f}%)")
        results.append([file_path.name, label, f"{prob:.4f}"])
        if not is_dog_index(idx):
            misleading.append((file_path.name, label, prob))

    # Save outputs
    save_results_csv(results, OUT_CSV)
    save_misleading(misleading, MIS_TXT, MIS_IMG_DIR, IMAGE_FOLDER)


# -------------------------
# ENTRY POINT
# -------------------------
if __name__ == "__main__":
    main()
