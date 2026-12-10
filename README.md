# 🧠 Brain Tumour AI Platform

Upload four MRI sequences, get a 3D tumour segmentation with an uncertainty map, and look at it on a slice viewer, as a 3D model, or in VR. A research prototype, not a medical device.

![rotation](docs/screenshots/rotation.gif)

| Slices with mask | Uncertainty on slices |
|---|---|
| ![mask](docs/screenshots/dark-1-slices-mask.jpg) | ![uncertainty](docs/screenshots/dark-2-slices-uncertainty.jpg) |

| 3D: boundary uncertainty on the surface | VR (emulated Meta Quest 3) |
|---|---|
| ![3d uncertainty](docs/screenshots/dark-4-model-3d-boundary-uncertainty.jpg) | ![vr](docs/screenshots/6-vr-headset-front.jpg) |

Case BraTS-PED-00008-000, uploaded through the form (4 passes).

## What it does

**3D (main part).** A SegResNet-VAE (MONAI, [Myronenko 2018](https://arxiv.org/abs/1810.11654)) trained on paediatric BraTS-PEDs takes T1c, T1n, T2w and T2-FLAIR NIfTI files and returns the tumour core, whole tumour and enhancing tumour. The page has:
- an axial slice viewer with the mask, the uncertainty heat map, or the plain MRI;
- volumes in mL and a mean uncertainty for the tumour;
- a 3D model (whole tumour, core, enhancing tumour, translucent brain) built with marching cubes and shown with three.js, with a WebXR button for a headset.

**Uncertainty.** The scan is predicted 1, 4 or 8 times (original plus mirrored copies, every `models/segmentation_3d*.onnx` counts as another model) and the probabilities are averaged. The binary entropy of the average is the uncertainty: 0 = sure, 1 = coin flip. On the surface the colour is the minimum of that entropy over a 5-voxel neighbourhood, so only a fuzzy boundary lights up, not every boundary. It shows where the model hesitates; it is not calibrated and it has not been checked against real errors.

**2D (earlier stage).** An EfficientNet-B0 classifier (glioma / meningioma / pituitary / no tumour) and a U-Net with an EfficientNet-B0 encoder that segments the tumour only when one is found.
- Classifier: Kaggle [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (Nickparvar).
- Segmenter: the Figshare [brain tumor dataset](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427) (T1-weighted contrast-enhanced slices with tumour masks). Its train/val/test split is random by slice, not by patient, so its test scores are optimistic.

## Run

```bash
uv sync
uv run uvicorn backend.api:app --host 0.0.0.0 --port 8000
cd frontend && npm install && npm run dev
```

Put the ONNX files in `models/` (they are not in git): `classification_model.onnx`, `segmentation_model.onnx` for 2D, `segmentation_3d*.onnx` for 3D. The page talks to port 8000 on the same host; set `VITE_API_URL` to change that. WebXR needs a secure context, so `localhost` works and a headset on the network needs HTTPS or port forwarding. VR was checked only in the Immersive Web Emulation Runtime (a Quest 3 emulator), not on a real headset.

GPU: with `onnxruntime-gpu` (and `nvidia-cudnn-cu12` etc.) the backend uses CUDA, otherwise the CPU. On an RTX 2050 (4 GB) one 160x192x128 window takes 0.64 s in fp16, 1.8 s in fp32 and 9 s on the CPU. The fp16 file comes from `onnxconverter_common.float16.convert_float_to_float16(model, keep_io_types=True)` (probabilities differ by less than 0.001). A whole request takes about 20 s with 1 pass and 50 s with 4.

## Training the 3D model

Recipe: SegResNet with 32 filters and the VAE branch, Adam with polynomial decay, intensity and flip augmentation, 160x192x128 crops, Dice plus BCE loss, bf16, 150 epochs (about 90 s per epoch on an AMD MI300X). Labels are BraTS-PEDs v1 (1 ET, 2 NET, 3 CC, 4 ED); TC = 1,2,3, WT = 1-4, ET = 1. Details are in `src/training_3d/config.yaml`.

```bash
python src/training_3d/test_pipeline.py     # synthetic check of labels, split, training loop and ONNX export
python src/training_3d/prepare_data.py      # downloads BraTS-PED/train (26 GB) from a Hugging Face mirror, writes the split
python src/training_3d/train.py             # resumes from runs/brats3d/checkpoints/last.ckpt if it exists
python src/training_3d/test.py --ckpt_path runs/brats3d/checkpoints/<best>.ckpt
python src/training_3d/export_onnx.py --ckpt_path runs/brats3d/checkpoints/<best>.ckpt   # writes models/segmentation_3d_model.onnx
python backend/test_api.py                  # synthetic check of the 3D endpoint, meshes and slice orientation
```

Result of the shipped checkpoint (epoch 141) on the 25 test patients: voxel Dice 0.80 (TC 0.86, WT 0.89, ET 0.65). This is not the lesion-wise metric of the BraTS challenge, and the checkpoint was picked among three by its test score, so the number is slightly optimistic. On an AMD machine keep the preinstalled ROCm torch and `pip install monai nibabel pytorch-lightning huggingface_hub pyyaml onnx onnxscript` instead of `uv sync`.

## Limits

NIfTI only (no DICOM), no authentication or audit log, one model trained on paediatric data, no clinical validation.
