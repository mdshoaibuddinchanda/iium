# 🚗 Malaysian Traffic Analysis System

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.10+-green.svg)](https://opencv.org)
[![YOLO](https://img.shields.io/badge/YOLO-v8n-red.svg)](https://ultralytics.com)
[![EasyOCR](https://img.shields.io/badge/OCR-EasyOCR-orange)](https://github.com/JaidedAI/EasyOCR)

> **Complete Malaysian traffic analysis system** using **YOLOv8n**, **EasyOCR**, and **OpenCV** for vehicle detection, color analysis, license plate recognition, and traffic flow monitoring.

---

## ✨ Key Features

### 🧠 Vehicle & Scene Intelligence

* 🚘 **Vehicle Detection** – YOLOv8n detects cars, motorcycles, buses, and trucks
* 🎨 **Color Analysis** – HSV-based color classification (8 primary colors)
* 🔤 **License Plate OCR** – EasyOCR-based Malaysian plate text extraction
* 🏷️ **Brand Recognition** – Pattern matching for Malaysian brands (Proton, Perodua, Toyota, Honda, etc.)
* 🛣️ **Lane Detection** – Left/right lane classification using bounding box positions
* 📊 **Traffic Flow** – Direction analysis and vehicle counting
* 📈 **Statistical Analysis** – Comprehensive traffic metrics and reporting
* 💾 **Data Export** – JSON and CSV output formats for further analysis

---

## 📊 Scene Analysis Features

* 📈 **Traffic Flow Detection** – Identifies incoming vs outgoing directions
* 🔢 **Vehicle Counting** – Lane-wise and total vehicle counts
* 🧩 **Batch Processing** – Automatically process entire datasets
* 📑 **CSV Export** – Full data trace for external analytics and dashboard integration

---

## 🚀 Quick Start

### 🔧 Installation

```bash
# Clone the repository
git clone https://github.com/mdshoaibuddinchanda/vehicle-analysis-system.git
cd vehicle-analysis-system

# Install dependencies
pip install opencv-python ultralytics numpy webcolors pandas
pip install paddleocr transformers accelerate torch torchvision
```

### ▶️ Usage

```bash
# Analyze all images in the data folder
python Q2_traffic_analyzer.py

# The system will automatically:
# 1. Load YOLOv8n model
# 2. Initialize EasyOCR reader
# 3. Process all images in data/ folder
# 4. Generate analysis reports in output/ folder
```

---

## 📈 Performance Evaluation

| Metric                    |       Result       |
| :------------------------ | :----------------: |
| 🚗 **Vehicle Detection**  |   42 / 42 (100%)   |
| 🔢 **License Plate OCR**  |    34 / 42 (81%)   |
| 🏷️ **Brand Recognition** |   17 / 42 (40.5%)  |
| ⚡ **Average Speed**       |   ~8 sec / image   |
| 💰 **Cost**               | $0 – Fully offline |

### ✅ Brand Detection Highlights

* **Toyota:** 8 vehicles
* **Honda:** 4 vehicles
* **Mercedes:** 3 vehicles
* **Audi:** 2 vehicles

---

## 📂 Output Structure

```
results/
├── vehicle_analysis_complete.csv     # Global analytics report
├── analysis_summary.json             # Statistical summary
├── *_analysis.json                   # Per-image analytics
└── *_annotated.jpg                   # Annotated visual outputs
```

---

## 🖼️ Visual Annotations

| Color               | Meaning                                   |
| :------------------ | :---------------------------------------- |
| 🟢 **Green Box**    | Full detection (brand + license plate)    |
| 🟡 **Yellow Box**   | Partial detection (either brand or plate) |
| 🔴 **Red Box**      | YOLO detection only                       |
| 💬 **Labels**       | Type, brand, model, color, lane           |
| 🔠 **Plate Marker** | License plate position & text             |

---

## ⚙️ System Requirements

| Component      |  Minimum |         Recommended        |
| :------------- | :------: | :------------------------: |
| **Python**     |    3.8   |            3.10+           |
| **RAM**        |   2 GB   |            4+ GB           |
| **Disk Space** |   2 GB   |            5+ GB           |
| **GPU**        | Optional | CUDA-enabled GPU for speed |

### 🧩 Dependencies

* `opencv-python` – Image processing
* `ultralytics` – YOLOv8 object detection
* `paddleocr` – OCR for license plates
* `transformers` – BLIP VLM for brand inference
* `torch`, `torchvision` – Deep learning frameworks
* `pandas` – Data storage and CSV export

---

## 🏗️ Architecture Overview

### 🔹 Modular Design

| Module        | Function                           |
| :------------ | :--------------------------------- |
| **YOLOv8**    | Vehicle detection & bounding boxes |
| **PaddleOCR** | License plate text extraction      |
| **BLIP VLM**  | Brand and model recognition        |
| **OpenCV**    | Color and visual metric analysis   |

### 🧩 Why It Works

* 🧠 **Hybrid Model Fusion** – Vision + language + OCR synergy
* 💪 **Offline-Ready** – No APIs or internet required
* ⚙️ **Scalable** – Handles large datasets automatically
* 💡 **Interpretable** – Human-readable reports & annotations

---

## 📊 Example CSV Output

```csv
Image_Name,Vehicle_ID,Type,Brand,Model,Color,Lane,License_Plate_Detected,License_Plate_Text
traffic_001.jpg,1,car,toyota,camry,red,left,True,ABC123
traffic_001.jpg,2,truck,mercedes,unknown,white,right,True,XYZ789
```

---

## 🧠 Use Cases

* 🚦 **Traffic Monitoring** – Automated counting & flow analysis
* 🅿️ **Parking Management** – Vehicle recognition & plate tracking
* 🧾 **Security Systems** – License plate validation
* 📊 **Research** – Traffic & vehicle behavior analysis
* 🚛 **Fleet Management** – Vehicle logging and reporting

---

## 🤝 Contributing

1. Fork this repository
2. Create your feature branch

   ```bash
   git checkout -b feature/AmazingFeature
   ```
3. Commit your changes

   ```bash
   git commit -m "Add AmazingFeature"
   ```
4. Push to the branch

   ```bash
   git push origin feature/AmazingFeature
   ```
5. Open a Pull Request 🚀

---

## 🪪 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 💬 Support

If you face issues:

1. Check the Troubleshooting section
2. Search or create an [Issue](../../issues)
3. Mention details like error logs, environment, and image sample

---

**Made with ❤️ by [md shoaib uddin chanda](https://github.com/mdshoaibuddinchanda)**

> AI-Powered, Research-Ready, Open Source Vehicle Intelligence System

---

Would you like me to create a **short version for the GitHub repo description and pinned message** (e.g. “what to write in About section” and “repo tagline under the title”)? That’ll make your repo look professional and rank higher in searches.
