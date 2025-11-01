# 🇲🇾 Malaysian License Plate Quality Analyzer

*An intelligent system for analyzing license plate damage and OCR quality by comparing front and rear vehicle images*

---

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.10+-green?logo=opencv)](https://opencv.org/)
[![EasyOCR](https://img.shields.io/badge/OCR-EasyOCR-orange)](https://github.com/JaidedAI/EasyOCR)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

---

## ✨ Features

✅ **Intelligent Damage Detection** – Analyzes character readability using OCR confidence scores
✅ **Paired Image Analysis** – Compares front and rear license plates for consistency validation
✅ **Advanced OCR Engine** – EasyOCR with Malaysian license plate pattern recognition
✅ **Quality Assessment** – Evaluates image sharpness, brightness, contrast, and noise levels
✅ **Detailed Reporting** – Generates comprehensive analysis reports with damage classifications
✅ **Batch Processing** – Processes entire datasets automatically with progress tracking
✅ **Flexible Architecture** – CPU/GPU support with configurable verbosity levels

---

## 🚀 Quick Start

### 🧩 Installation

```bash
# Clone this repository
git clone https://github.com/mdshoaibuddinchanda/malaysian-license-plate-analyzer.git
cd malaysian-license-plate-analyzer

# Install dependencies
pip install opencv-python numpy easyocr

# Optional (for GPU acceleration)
pip install torch torchvision
```

---

### ⚙️ Basic Usage

```bash
# Run analyzer
python Q1_code.py --dataset ./dataset

# Specify output directory
python Q1_code.py --dataset ./dataset --output ./result

# Enable GPU acceleration (if CUDA available)
python Q1_code.py --dataset ./dataset --gpu

# Run in quiet mode
python Q1_code.py --dataset ./dataset --quiet
```

---

## 📁 Dataset Structure

### ✅ Option 1 — Standard Layout

```
dataset/
├── data/
│   ├── front/
│   │   ├── plate001.jpg
│   │   ├── plate002.jpg
│   │   └── ...
│   └── rear/
│       ├── plate001.jpg
│       ├── plate002.jpg
│       └── ...
```

### ✅ Option 2 — Simplified Layout

```
dataset/
├── front/
│   ├── plate001.jpg
│   └── ...
└── rear/
    ├── plate001.jpg
    └── ...
```

📝 **Note:**
Filenames in `front/` and `rear/` **must match exactly** (e.g. `car123.jpg` ↔ `car123.jpg`).

---

## 🔍 Analysis Details

### 🧠 Character Damage Classification

| Level        | OCR Confidence | Character Count | Description                                   |
| :----------- | :------------- | :-------------- | :-------------------------------------------- |
| **Severe**   | 0% - 30%       | 0-3 chars       | No readable characters or major corruption    |
| **Moderate** | 30% - 60%      | 4-5 chars       | Some characters missing or unclear            |
| **Mild**     | 60% - 80%      | 6+ chars        | All characters visible but low OCR confidence |
| **None**     | 80% - 100%     | 6+ chars        | Perfectly readable with high confidence       |

---

### 📈 Quality Metrics

| Metric         | Description                         |
| :------------- | :---------------------------------- |
| **Sharpness**  | Laplacian variance (blur detection) |
| **Brightness** | Mean pixel intensity                |
| **Contrast**   | Standard deviation of pixel values  |
| **Noise**      | High-frequency pixel variation      |

---

### 🇲🇾 Supported Malaysian Plate Formats

* `ABC1234` → Standard format
* `AB123A` → Alternate style
* `1234ABC` → Numeric prefix
* `A1234BC` → Single-letter prefix
* `WAB1234` → Wilayah Persekutuan plates

---

## 📊 Real Output Example

```
🇲🇾 MALAYSIAN LICENSE PLATE ANALYSIS REPORT
============================================================

📊 SUMMARY
Total pairs analyzed: 12
Pairs with damage: 7 (58.3%)
Text matches: 0 (0.0%)

📋 DETAILED ANALYSIS
1. car (1)
   Verdict: NO DAMAGE DETECTED
   Front: 'J53220' (82.1%)
   Rear:  'JFS3220' (51.9%)
   Match: ❌
   Issues: TEXT MISMATCH: 'J53220' vs 'JFS3220'

2. car (11)
   Verdict: REAR PLATE DAMAGED
   Front: 'JHR3261' (75.0%)
   Rear:  '' (0.0%)
   Match: ❌
   Issues: REAR: SEVERE DAMAGE - 0/6 chars readable
```

**🧾 Output Location:**
Results are automatically saved in `assignment_part_a/Q1_License Plate/results/result.txt` with timestamp.

---

## 🧠 API Example

```python
from license_plate_analyzer import LicensePlateAnalyzer
import cv2

analyzer = LicensePlateAnalyzer(use_gpu=False, verbose=True)
results = analyzer.process_dataset("./dataset", "./result")

front_img = cv2.imread("front.jpg")
rear_img = cv2.imread("rear.jpg")
result = analyzer.compare_pair(front_img, rear_img, "test_pair")

print(result['verdict'], result['issues'])
```

---

## ⚙️ Command-Line Options

| Option          | Description             | Default    |
| :-------------- | :---------------------- | :--------- |
| `--dataset, -d` | Path to dataset folder  | *required* |
| `--output, -o`  | Output directory        | `result`   |
| `--gpu`         | Use GPU acceleration    | `False`    |
| `--quiet, -q`   | Reduce output verbosity | `False`    |

---

## 🧩 Requirements

### 🖥️ System

* Python ≥ 3.8
* OpenCV ≥ 4.5
* NumPy ≥ 1.19
* EasyOCR ≥ 1.6

### ⚙️ Optional

* PyTorch ≥ 1.9 (for GPU OCR)

Install all:

```bash
pip install -r requirements.txt
```

---

## 🐛 Troubleshooting

**❌ EasyOCR not installing?**

```bash
pip install easyocr==1.7.0
```

**💻 GPU not detected?**

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

If `False`, install CUDA-compatible PyTorch:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

**📷 No image pairs found?**

* Check folder names (`front/`, `rear/`)
* Ensure file names match exactly
* Verify extensions (`.jpg`, `.png`, `.bmp`)

---

## 🤝 Contributing

1. **Fork** this repo
2. **Create** a feature branch → `git checkout -b feature/my-feature`
3. **Commit** changes → `git commit -m "Add my feature"`
4. **Push** → `git push origin feature/my-feature`
5. **Open** a Pull Request 🎉

---

## 📜 License

This project is licensed under the [MIT License](LICENSE).

---

## 🙏 Acknowledgments

* 🧠 [EasyOCR](https://github.com/JaidedAI/EasyOCR) — OCR backbone
* 🧩 [OpenCV](https://opencv.org/) — Image processing
* 🇲🇾 Malaysian transport database specs for plate formats

---

> **Made with ❤️ for Malaysian License Plate Analysis**
> — *by Shoaib Chanda*

---


