# 🧠 Brain Tumour AI Platform

A research prototype for the MRI analysis, get a 3D tumour segmentation with an uncertainty map, and look at it on a slice viewer, as a 3D model, or in VR.

![rotation](docs/screenshots/rotation.gif)

| Slices with mask | Uncertainty on slices |
|---|---|
| ![mask](docs/screenshots/dark-1-slices-mask.jpg) | ![uncertainty](docs/screenshots/dark-2-slices-uncertainty.jpg) |

| 3D: boundary uncertainty on the surface | VR (emulated Meta Quest 3) |
|---|---|
| ![3d uncertainty](docs/screenshots/dark-4-model-3d-boundary-uncertainty.jpg) | ![vr](docs/screenshots/6-vr-headset-front.jpg) |

Case BraTS-PED-00008-000, uploaded through the form (4 passes).

## What it does

**3D (main part).** A SegResNet-VAE (MONAI, [Myronenko 2018](https://arxiv.org/abs/1810.11654)) trained on the paediatric [BraTS-PEDs](https://www.cancerimagingarchive.net/collection/brats-peds/) data ([paper](https://arxiv.org/abs/2305.17033)) takes T1c, T1n, T2w and T2-FLAIR NIfTI files and returns the tumour core, whole tumour and enhancing tumour. The page has:
- an axial slice viewer with the mask, the uncertainty heat map, or the plain MRI;
- volumes in mL and a mean uncertainty for the tumour;
- a 3D model (whole tumour, core, enhancing tumour, translucent brain) built with marching cubes and shown with three.js, with a WebXR button for a headset.

**Uncertainty.** The scan is predicted 1, 4 or 8 times (original plus mirrored copies, every `models/segmentation_3d*.onnx` counts as another model) and the probabilities are averaged. The binary entropy of the average is the uncertainty: 0 = sure, 1 = coin flip. On the surface the colour is the minimum of that entropy over a 5-voxel neighbourhood, so only a fuzzy boundary lights up, not every boundary. It shows where the model hesitates.

**2D (earlier stage).** An EfficientNet-B0 classifier (glioma / meningioma / pituitary / no tumour) and a U-Net with an EfficientNet-B0 encoder that segments the tumour only when one is found.
- Classifier: Kaggle [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (Nickparvar).
- Segmenter: the Figshare [brain tumor dataset](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427) (T1-weighted contrast-enhanced slices with tumour masks).

## Run

```bash
uv sync
uv run uvicorn backend.api:app --host 0.0.0.0 --port 8000
cd frontend && npm install && npm run dev
```

Put the ONNX files in `models/`: `classification_model.onnx`, `segmentation_model.onnx` for 2D, `segmentation_3d*.onnx` for 3D (several files form an ensemble). The page talks to port 8000 on the same host; set `VITE_API_URL` to change that.

## Training the 3D model

Recipe: SegResNet with 32 filters and the VAE branch, Adam with polynomial decay, intensity and flip augmentation, 160x192x128 crops, Dice plus BCE loss, bf16, 150 epochs (about 90 s per epoch on an AMD MI300X). Labels are BraTS-PEDs v1 (1 ET, 2 NET, 3 CC, 4 ED); TC = 1,2,3, WT = 1-4, ET = 1. Details are in `src/training_3d/config.yaml`. Download BraTS-PEDs yourself and unpack it to `data/BraTS-PED/train/<subject>/<subject>-{t1c,t1n,t2w,t2f,seg}.nii.gz`.

```bash
python src/training_3d/prepare_data.py      # checks the labels of data/BraTS-PED/train and writes the patient-level split
python src/training_3d/train.py             # resumes from runs/brats3d/checkpoints/last.ckpt if it exists
python src/training_3d/test.py --ckpt_path runs/brats3d/checkpoints/<best>.ckpt   # Dice on the test split
python src/training_3d/export_onnx.py --ckpt_path runs/brats3d/checkpoints/<best>.ckpt   # writes models/segmentation_3d_model.onnx
```

Result of the shipped checkpoint (epoch 141) on the 25 test patients: voxel Dice 0.80 (TC 0.86, WT 0.89, ET 0.65). This is not the lesion-wise metric of the BraTS challenge, and the checkpoint was picked among three by its test score, so the number is slightly optimistic.

