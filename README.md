# 🧠 Brain Tumor AI Diagnostic Platform (2D & 3D)

A comprehensive, end-to-end deep learning diagnostic system for neuroimaging. This platform supports both rapid 2D MRI classification/segmentation and advanced 3D volumetric tumor segmentation using NIfTI files.

## 🚀 Features

### 1. 2D Diagnostic Workstation
- **Classification Model (EfficientNet-B0)**: A lightweight, highly accurate model (~4.05M params) that categorizes 2D MRI scans into Glioma, Meningioma, Pituitary, or Healthy.
- **Conditional Segmentation (U-Net)**: A U-Net architecture with an EfficientNet-B0 encoder (~7.43M params) that activates **only if a tumor is detected**. It generates precise, pixel-perfect boundaries of the tumor, saving computational resources on healthy scans.

### 2. 3D Volumetric Segmentation Workstation
- **Architecture**: A powerful 3D architecture (SegResNet) utilizing sliding window inference via the MONAI framework.
- **Input**: Processes multi-modal 3D NIfTI sequences (`T1`, `T1ce`, `T2`, `FLAIR`).
- **Output**: Detailed voxel-level segmentation of intra-tumoral structures:
  - 🔴 **Tumor Core (TC)**
  - 🟢 **Whole Tumor (WT)**
  - 🔵 **Enhancing Tumor (ET)**
- **Interactive Slider**: Allows clinicians to scrub through the Z-axis (axial plane) of the patient's brain with color-coded tumor overlays.

## ⚙️ Tech Stack & Architecture

- **Deep Learning**: PyTorch, PyTorch Lightning, MONAI
- **Inference Engine**: ONNX Runtime (CPU/CUDA)
- **Backend API**: FastAPI, Uvicorn
- **Frontend SPA**: React.js, Vite

## 🛠️ How to Run

1. **Clone the repository and install dependencies:**
   ```bash
   git clone https://github.com/AlexanderSychev2005/brain_tumour_diagnostic_system.git
   cd brain_tumour_diagnostic_system
   uv sync
   ```

2. **Start the Unified Backend API:**
   ```bash
   uv run uvicorn backend.api:app --host 0.0.0.0 --port 8000
   ```

3. **Start the Frontend UI:**
   ```bash
   cd frontend
   npm install
   npm run dev
   ```
