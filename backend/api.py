import os
import io
import base64
import itertools
import shutil
import tempfile
from glob import glob

import cv2
import numpy as np
import yaml
import torch
from PIL import Image
from scipy import ndimage
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import onnxruntime as ort
from monai.inferers import sliding_window_inference

# Add the src folder to path so we can import 3d_training dataset module
import sys
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT_DIR)

from src.training_3d.dataset import get_transforms

def add_nvidia_dlls():
    """pip's onnxruntime-gpu needs the DLLs of the nvidia-* wheels (cuDNN compiles kernels with nvrtc/nvjitlink) on the Windows DLL path."""
    import importlib.util
    spec = importlib.util.find_spec("nvidia")
    if spec and hasattr(os, "add_dll_directory"):
        for root in spec.submodule_search_locations:
            for b in glob(os.path.join(root, "*", "bin")):
                os.add_dll_directory(b)
                os.environ["PATH"] = b + os.pathsep + os.environ["PATH"]
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()


add_nvidia_dlls()

app = FastAPI(title="St. Bonaventure Unified MRI Diagnostics")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2D Classes
classes_2d = ["glioma", "meningioma", "notumor", "pituitary"]

# Global Sessions
MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(ROOT_DIR, "models"))
cls_session_2d = None
seg_session_2d = None
seg_sessions_3d = []   # every models/segmentation_3d*.onnx: several files form an ensemble
CONFIG_3D = None

MIN_TUMOR_VOXELS = 100   # 0.1 mL at 1 mm voxels; smaller predictions are treated as noise
ALPHA = 0.5
COLORS = {"wt": (0, 255, 0), "tc": (255, 0, 0), "et": (0, 100, 255)}
# axes of (batch, channel, x, y, z) to flip: 1 pass, 4 passes (identity + one axis), 8 passes (all combinations)
FLIPS = {
    1: [()],
    4: [()] + [(a,) for a in (2, 3, 4)],
    8: [c for r in range(4) for c in itertools.combinations((2, 3, 4), r)],
}


@app.on_event("startup")
def load_models():
    global cls_session_2d, seg_session_2d, seg_sessions_3d, CONFIG_3D
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']

    # 2D Models
    cls_session_2d = ort.InferenceSession(os.path.join(MODEL_DIR, "classification_model.onnx"), providers=providers)
    seg_session_2d = ort.InferenceSession(os.path.join(MODEL_DIR, "segmentation_model.onnx"), providers=providers)

    # 3D Config and Model(s)
    config_path = os.path.join(ROOT_DIR, "src", "training_3d", "config.yaml")
    with open(config_path, 'r', encoding='utf-8') as f:
        CONFIG_3D = yaml.safe_load(f)
    paths_3d = sorted(glob(os.path.join(MODEL_DIR, "segmentation_3d*.onnx")))
    seg_sessions_3d = [ort.InferenceSession(p, providers=providers) for p in paths_3d]

# 2D Helpers
def preprocess_image_2d(image_np: np.ndarray) -> np.ndarray:
    img = cv2.resize(image_np, (224, 224))
    img = img.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = (img - mean) / std
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, axis=0)
    return img

def softmax_2d(x: np.ndarray) -> np.ndarray:
    e_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e_x / np.sum(e_x, axis=1, keepdims=True)

def sigmoid_2d(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))

# 3D Helpers
def normalize_image_3d(img):
    img = img - np.min(img)
    max_val = np.max(img)
    if max_val > 0:
        img = img / max_val
    return (img * 255).astype(np.uint8)


def make_infer(session):
    name = session.get_inputs()[0].name
    return lambda x: torch.from_numpy(session.run(None, {name: x.cpu().numpy()})[0]).to(x.device)


def predict_probs(image, infers, roi_size, tta):
    """Mean sigmoid probability (C, X, Y, Z) over models x mirrored copies of the input (Myronenko's TTA)."""
    total, n = 0, 0
    for infer in infers:
        for axes in FLIPS[tta]:
            x = torch.flip(image, axes) if axes else image
            p = torch.sigmoid(sliding_window_inference(x, roi_size, 2, infer))
            total = total + (torch.flip(p, axes) if axes else p)
            n += 1
    return (total / n)[0].numpy()


def entropy_map(probs):
    """Predictive entropy in bits of the averaged prediction, maximum over channels: 0 = sure, 1 = coin flip."""
    p = np.clip(probs, 1e-6, 1 - 1e-6)
    return (-(p * np.log2(p) + (1 - p) * np.log2(1 - p))).max(0)


def orient(a):
    """(..., x, y) -> (..., rows, cols) with anterior at the top. Works on 2D slices and on (C, x, y) stacks."""
    return np.swapaxes(a, -1, -2)[..., ::-1, :]


def _b64(a, dtype):
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode()


def jpeg_b64(rgb):
    buf = io.BytesIO()
    Image.fromarray(rgb.astype(np.uint8)).save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def render_slices(bg, masks, unc):
    """bg (X,Y,Z) uint8; masks (3,X,Y,Z) bool in the order TC, WT, ET; unc (X,Y,Z) in [0,1]."""
    out = {"slices": [], "raw_slices": [], "unc_slices": []}
    for z in range(bg.shape[2]):
        raw = np.repeat(orient(bg[:, :, z])[..., None], 3, axis=-1).astype(np.float32)
        m = orient(masks[:, :, :, z])
        shown = raw.copy()
        # nested regions (ET inside TC inside WT): paint the largest first so every region stays visible
        for ch, color in ((1, COLORS["wt"]), (0, COLORS["tc"]), (2, COLORS["et"])):
            shown[m[ch]] = shown[m[ch]] * (1 - ALPHA) + np.array(color) * ALPHA

        u = orient(unc[:, :, z])
        heat = cv2.cvtColor(cv2.applyColorMap((u * 255).astype(np.uint8), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
        a = (np.clip(u * 2, 0, 1) * 0.8)[..., None]  # near-zero uncertainty stays transparent
        out["slices"].append(jpeg_b64(shown))
        out["raw_slices"].append(jpeg_b64(raw))
        out["unc_slices"].append(jpeg_b64(raw * (1 - a) + heat * a))
    return out


def make_mesh(mask, center, unc=None, sigma=1.0, step=1):
    """Marching cubes on a smoothed mask (voxel = 1 mm). Vertices are centred and rotated to three.js axes:
    x = -R (patient left), y = superior, z = anterior toward the viewer. `u` is the uncertainty at each vertex (0-255)."""
    if mask.sum() < MIN_TUMOR_VOXELS:
        return None
    vol = np.pad(gaussian_filter(mask.astype(np.float32), sigma), 1)
    try:
        verts, faces, _, _ = marching_cubes(vol, level=0.5, step_size=step)
    except ValueError:  # smoothing removed the whole mask
        return None
    verts -= 1
    mesh = {"n_vertices": len(verts), "n_faces": len(faces), "u": None}
    if unc is not None:
        idx = np.clip(np.rint(verts).astype(int), 0, np.array(mask.shape) - 1)
        mesh["u"] = _b64(unc[idx[:, 0], idx[:, 1], idx[:, 2]] * 255, np.uint8)
    v = (verts - center)[:, [0, 2, 1]] * np.array([-1, 1, 1])  # (x, y, z) -> (-x, z, y), a proper rotation
    mesh["vertices"] = _b64(v, "<f4")
    mesh["faces"] = _b64(faces, "<u4")
    return mesh


@app.post("/predict/2d")
async def predict_2d(file: UploadFile = File(...)) -> dict:
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    original_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    original_np = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB)

    input_tensor = preprocess_image_2d(original_np)
    cls_outputs = cls_session_2d.run(None, {"input": input_tensor})[0]
    probabilities = softmax_2d(cls_outputs)[0]

    predicted_idx = np.argmax(probabilities)
    predicted_class = classes_2d[predicted_idx]
    prob_dict = {classes_2d[i]: float(probabilities[i]) for i in range(len(classes_2d))}

    overlay_img = original_np.copy()
    if predicted_class != "notumor":
        gray = cv2.cvtColor(original_np, cv2.COLOR_RGB2GRAY)
        seg_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        seg_input = preprocess_image_2d(seg_rgb)

        seg_logits = seg_session_2d.run(None, {"input": seg_input})[0]
        preds = (sigmoid_2d(seg_logits) > 0.5).astype(np.float32)[0, 0]

        preds_resized = cv2.resize(
            preds,
            (original_np.shape[1], original_np.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )

        green_mask = np.zeros_like(original_np)
        green_mask[:, :, 1] = 255
        alpha = 0.4
        mask_indices = preds_resized == 1
        overlay_img[mask_indices] = cv2.addWeighted(
            original_np[mask_indices], 1 - alpha, green_mask[mask_indices], alpha, 0
        )

    _, buffer_orig = cv2.imencode(".png", cv2.cvtColor(original_np, cv2.COLOR_RGB2BGR))
    img_str_orig = base64.b64encode(buffer_orig).decode("utf-8")
    _, buffer_overlay = cv2.imencode(".png", cv2.cvtColor(overlay_img, cv2.COLOR_RGB2BGR))
    img_str = base64.b64encode(buffer_overlay).decode("utf-8")

    return {
        "prediction": predicted_class,
        "probabilities": prob_dict,
        "image_base64": "data:image/png;base64," + img_str_orig,
        "overlay_base64": "data:image/png;base64," + img_str,
    }


@app.post("/predict/3d")
def predict_3d(files: list[UploadFile] = File(...), tta: int = 1):
    """tta = number of mirrored passes per model (1, 4 or 8). More passes give a smoother uncertainty map."""
    if tta not in FLIPS:
        raise HTTPException(400, f"tta must be one of {sorted(FLIPS)}")
    if not seg_sessions_3d:
        raise HTTPException(503, f"No segmentation_3d*.onnx model in {MODEL_DIR}")

    temp_dir = tempfile.mkdtemp()
    try:
        paths = {}
        saved = []
        for f in files:
            file_path = os.path.join(temp_dir, os.path.basename(f.filename))
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(f.file, buffer)
            saved.append(file_path)
            fname = f.filename.lower()
            if "t1c" in fname or "t1ce" in fname:
                paths["t1c"] = file_path
            elif "t1n" in fname or "t1" in fname and "t1c" not in fname:
                paths["t1n"] = file_path
            elif "t2w" in fname or "t2" in fname and "t2f" not in fname:
                paths["t2w"] = file_path
            elif "t2f" in fname or "flair" in fname:
                paths["t2f"] = file_path

        if len(paths) < 4:  # names not recognised: assume the upload order t1c, t1n, t2w, t2f
            if len(saved) != 4:
                raise HTTPException(400, "Upload exactly 4 NIfTI files: t1c, t1n, t2w, t2f")
            paths = dict(zip(["t1c", "t1n", "t2w", "t2f"], saved))
        paths["label"] = paths["t1c"]  # the transform pipeline expects a label key; it is not used for inference

        roi_size = tuple(CONFIG_3D['data']['spatial_size'])
        data = get_transforms(spatial_size=roi_size, is_train=False)(paths)
        image = data["image"].unsqueeze(0)

        with torch.no_grad():
            probs = predict_probs(image, [make_infer(s) for s in seg_sessions_3d], roi_size, tta)
        image_np = image[0].numpy()
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    masks = probs > 0.5                      # channels: TC, WT, ET
    unc = entropy_map(probs)
    # The scans are skull-stripped, but the "background" is not clean: outside the head it is exactly 0 and
    # inside the box there is noise that z-scoring turns into about -0.65. Tissue is > 0 in at least one sequence.
    brain = ndimage.binary_fill_holes(image_np.max(0) > 0.02)
    labels, n = ndimage.label(brain)
    if n > 1:
        brain = labels == (np.argmax(ndimage.sum(brain, labels, range(1, n + 1))) + 1)
    t1c = image_np[0]
    bg = normalize_image_3d(np.where(brain, t1c, t1c[brain].min() if brain.any() else 0))  # channel 0 is t1c, background black
    nz = np.argwhere(brain)
    center = (nz.min(0) + nz.max(0)) / 2 if len(nz) else np.zeros(3)

    wt = masks[1]
    # On a surface the entropy is high by construction (the surface is where p crosses 0.5). The minimum over a
    # 5-voxel neighbourhood is high only where the whole band around the boundary is uncertain, i.e. a fuzzy boundary.
    fuzz = ndimage.minimum_filter(unc, size=5)
    meshes = {
        "brain": make_mesh(brain, center, sigma=2.0, step=2),
        "wt": make_mesh(wt, center, fuzz),
        "tc": make_mesh(masks[0], center, fuzz),
        "et": make_mesh(masks[2], center, fuzz),
    }
    return {
        **render_slices(bg, masks, unc),
        "z_dim": bg.shape[2],
        "tumor_detected": bool(wt.sum() >= MIN_TUMOR_VOXELS),
        "volumes_ml": {k: float(masks[i].sum()) / 1000 for i, k in enumerate(("tc", "wt", "et"))},  # 1 mm voxels
        "mean_uncertainty": float(entropy_map(probs[1:2])[wt].mean()) if wt.any() else None,  # WT channel only: ET is absent in many tumours and would dominate
        "passes": tta * len(seg_sessions_3d),
        "meshes": meshes,
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
