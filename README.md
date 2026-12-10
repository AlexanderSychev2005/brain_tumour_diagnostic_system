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
- **Uncertainty maps**: the prediction is averaged over mirrored copies of the scan (1, 4 or 8 passes, and over every `models/segmentation_3d*.onnx` if there are several). The predictive entropy of that average is shown as a heat map on the slices and as a colour on the tumor surface.
- **3D / VR model**: the whole tumor, tumor core and enhancing tumor (and a translucent brain for context) are turned into meshes with marching cubes and shown with three.js. The same page has a WebXR button for a headset.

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

   The page talks to the backend on the same host (port 8000); set `VITE_API_URL` to change that.
   WebXR needs a secure context: `localhost` works, a headset on the network needs HTTPS or port forwarding
   (for a Quest, `adb reverse` of ports 5173 and 8000, not tested here). Without a headset use a WebXR emulator extension.

## Screenshots

Case BraTS-PED-00008-000 from the test split, uploaded through the form (4 passes).

| Slices with mask | Uncertainty on slices |
|---|---|
| ![mask](docs/screenshots/light-1-slices-mask.jpg) | ![uncertainty](docs/screenshots/light-2-slices-uncertainty.jpg) |

| 3D model | Boundary uncertainty on the surface |
|---|---|
| ![3d](docs/screenshots/light-3-model-3d.jpg) | ![3d uncertainty](docs/screenshots/light-4-model-3d-boundary-uncertainty.jpg) |

Dark theme:

| Slices with mask | Uncertainty on slices |
|---|---|
| ![mask](docs/screenshots/dark-1-slices-mask.jpg) | ![uncertainty](docs/screenshots/dark-2-slices-uncertainty.jpg) |

| 3D model | Boundary uncertainty on the surface |
|---|---|
| ![3d](docs/screenshots/dark-3-model-3d.jpg) | ![3d uncertainty](docs/screenshots/dark-4-model-3d-boundary-uncertainty.jpg) |

![rotation](docs/screenshots/rotation.gif)

VR, seen through an emulated Meta Quest 3 (Immersive Web Emulation Runtime): the model hangs 0.9 m in front of the viewer and the emulated headset can walk around it.

| Front | Side |
|---|---|
| ![vr front](docs/screenshots/6-vr-headset-front.jpg) | ![vr side](docs/screenshots/7-vr-headset-side.jpg) |

## 🔬 Training the 3D model

The recipe follows Myronenko (BraTS 2018, [arXiv 1810.11654](https://arxiv.org/abs/1810.11654)): SegResNet with 32 filters, the VAE regularization branch, Adam with polynomial decay, intensity scale/shift and flip augmentation, a 160x192x128 patch. See `src/training_3d/config.yaml` for the deviations (two crops per volume, Dice plus BCE loss).

Labels are BraTS-PEDs v1 (1 ET, 2 NET, 3 CC, 4 ED) and the channels are TC = 1,2,3, WT = 1-4, ET = 1.

```bash
python src/training_3d/test_pipeline.py     # synthetic check of labels, split, training loop and ONNX export
python src/training_3d/prepare_data.py      # downloads BraTS-PED/train (26 GB) from a Hugging Face mirror, checks labels, writes the split
python src/training_3d/train.py             # resumes from runs/brats3d/checkpoints/last.ckpt if it exists
python src/training_3d/test.py --ckpt_path runs/brats3d/checkpoints/<best>.ckpt
python src/training_3d/export_onnx.py --ckpt_path runs/brats3d/checkpoints/<best>.ckpt   # writes models/segmentation_3d_model.onnx
python backend/test_api.py                  # synthetic check of the 3D endpoint, meshes and slice orientation
```

The backend uses the GPU when `onnxruntime-gpu` (with `nvidia-cudnn-cu12` etc.) is installed, otherwise the CPU. On an RTX 2050 (4 GB) one 160x192x128 window takes 0.64 s in fp16 against 1.8 s in fp32 and 9 s on the CPU; the fp16 file is made with `onnxconverter_common.float16.convert_float_to_float16(model, keep_io_types=True)` (probabilities differ by less than 0.001). Keep only the model you want to use in `models/`: every `segmentation_3d*.onnx` there joins the ensemble.

On an AMD machine keep the preinstalled ROCm torch and `pip install monai nibabel pytorch-lightning huggingface_hub pyyaml onnx onnxscript` instead of `uv sync`.
