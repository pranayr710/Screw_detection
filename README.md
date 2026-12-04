# 🔩 SCREW-DETECT: Self-Supervised Industrial Screw Defect Detection

> **Moved.** This project is now part of [ForgeVision](https://github.com/pranayr710/forgevision) (`anomaly/screw/`), with its history kept. This repository is archived and no longer updated.

Built by Himesh Reddy Konda.

![Models](https://img.shields.io/badge/Backbone-Wide--ResNet50-orange)
![UI](https://img.shields.io/badge/Interface-Gradio--v2.0-blueviolet)

**SCREW-DETECT** is a high-precision, self-supervised anomaly detection system designed for industrial quality control of fasteners. By leveraging the **PatchCore** paradigm and hierarchical feature extraction, it separates good from defective screws without any defective samples in training.

## 🌟 Key Achievements
- **🛡️ Self-Supervised**: Trained exclusively on "good" images, eliminating the need for expensive and rare defect labels.
- **🔍 Sub-pixel Localization**: Generates pixel-accurate heatmaps highlighting scratches (head/neck), thread damage, and manipulations.

## 📊 Performance Statistics

| Metric | Value | Note |
|--------|-------|------|
| **Image AUROC** | 0.927 | MVTec AD screw, full test set (160 images), CPU, measured in ForgeVision `results/anomaly.json` |
| **Pixel AUROC / AUPRO@0.3** | 0.965 / 0.831 | same run |
| **Inference Time** | 71 ms/img (CPU, 4 threads) | with a 1% greedy coreset in ForgeVision |

## 🛠️ Methodology

The system employs a frozen **Wide-ResNet50** feature extractor to capture multi-layer patch representations. A compact memory bank stores a coreset of normal patch distributions. During inference, test patches are compared via k-Nearest Neighbor (k-NN) distance scoring against the memory bank.

- **Feature Fusion**: Integrates layers 1, 2, and 3 for multi-scale context.
- **Memory bank subsampling**: a random 10% of patches (not a greedy coreset; ForgeVision replaces it with greedy k-center selection).
- **Adaptive Scoring**: Pixel-wise anomaly severity maps are post-processed with Gaussian smoothing to suppress manufacturing noise.

## 🚀 Getting Started

### Prerequisites
- Python 3.9+
- [Git LFS](https://git-lfs.github.com/) (Required for the 2.1GB Memory Bank file)

### Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/pranayr710/Screw_detection.git
   cd Screw_detection
   ```
2. Setup environment:
   ```bash
   python -m venv env
   source env/bin/Scripts/activate  # Windows: .\env\Scripts\activate
   pip install -r requirements.txt
   ```

### Running the UI Demo
Launch the interactive inspector to scan screw images:
```bash
python app.py
```

### CLI Inference
```bash
python screw_inference.py --image_path path/to/screw.png
```

## 📁 Repository Structure
- `app.py`: Gradio-based Industrial UI.
- `model.py`: Feature extraction logic (Wide-ResNet50).
- `memory_bank.py`: Memory bank management and loading.
- `memory_bank_perfect.pt`: **(LFS)** Pre-trained memory bank for the MVTec screw category.
- `screw/`: Dataset directory structure.

## 📄 Documentation & Paper
Detailed technical analysis and methodology can be found in the [Full Documentation/Paper](ScrewDefect-Detection-Paper.md) included in this repository.

## Data
MVTec AD is licensed CC BY-NC-SA 4.0 (non-commercial).

