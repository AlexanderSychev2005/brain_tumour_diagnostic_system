import os
import io
import base64
import shutil
import tempfile
import cv2
import numpy as np
import yaml
import torch
from PIL import Image

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import onnxruntime as ort
from monai.inferers import sliding_window_inference
from monai.transforms import AsDiscrete

# Add the src folder to path so we can import 3d_training dataset module
import sys
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT_DIR)

from src.training_3d.dataset import get_transforms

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
cls_session_2d = None
seg_session_2d = None
seg_session_3d = None
CONFIG_3D = None
POST_PRED_3D = AsDiscrete(threshold=0.5)

@app.on_event("startup")
def load_models():
    global cls_session_2d, seg_session_2d, seg_session_3d, CONFIG_3D
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    
    # 2D Models
    cls_session_2d = ort.InferenceSession(os.path.join(ROOT_DIR, "models", "classification_model.onnx"), providers=providers)
    seg_session_2d = ort.InferenceSession(os.path.join(ROOT_DIR, "models", "segmentation_model.onnx"), providers=providers)
    
    # 3D Config and Model
    config_path = os.path.join(ROOT_DIR, "src", "training_3d", "config.yaml")
    with open(config_path, 'r', encoding='utf-8') as f:
        CONFIG_3D = yaml.safe_load(f)
    seg_session_3d = ort.InferenceSession(os.path.join(ROOT_DIR, "models", "segmentation_3d_model.onnx"), providers=providers)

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
async def predict_3d(files: list[UploadFile] = File(...)):
    temp_dir = tempfile.mkdtemp()
    paths = {}
    for f in files:
        file_path = os.path.join(temp_dir, f.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(f.file, buffer)
        fname = f.filename.lower()
        if "t1c" in fname or "t1ce" in fname:
            paths["t1c"] = file_path
        elif "t1n" in fname or "t1" in fname and "t1c" not in fname:
            paths["t1n"] = file_path
        elif "t2w" in fname or "t2" in fname and "t2f" not in fname:
            paths["t2w"] = file_path
        elif "t2f" in fname or "flair" in fname:
            paths["t2f"] = file_path

    if len(paths) < 4:
        keys = ["t1c", "t1n", "t2w", "t2f"]
        for i, f in enumerate(files):
            if i < 4:
                file_path = os.path.join(temp_dir, f.filename)
                paths[keys[i]] = file_path
    paths["label"] = paths["t1c"]

    transforms = get_transforms(spatial_size=tuple(CONFIG_3D['data']['spatial_size']), is_train=False)
    data = transforms(paths)
    
    image_tensor = data["image"].unsqueeze(0)
    
    def onnx_inferer(x):
        x_np = x.cpu().numpy()
        ort_inputs = {seg_session_3d.get_inputs()[0].name: x_np}
        ort_outs = seg_session_3d.run(None, ort_inputs)
        return torch.from_numpy(ort_outs[0]).to(x.device)

    with torch.no_grad():
        roi_size = tuple(CONFIG_3D['data']['spatial_size'])
        sw_batch_size = 4
        outputs = sliding_window_inference(image_tensor, roi_size, sw_batch_size, onnx_inferer)
        outputs = [POST_PRED_3D(i) for i in outputs][0]

    image_np = image_tensor[0].numpy()
    mask_np = outputs.numpy()
    
    bg_mri = image_np[0]
    bg_mri = normalize_image_3d(bg_mri)
    
    Z_dim = bg_mri.shape[2]
    slices_b64 = []
    raw_slices_b64 = []
    
    for z in range(Z_dim):
        bg_slice = bg_mri[:, :, z]
        mask_slice = mask_np[:, :, :, z]
        
        bg_slice = np.transpose(bg_slice)
        mask_slice = np.transpose(mask_slice, axes=(0, 2, 1))
        bg_slice = np.flipud(bg_slice)
        mask_slice = np.flipud(mask_slice)
        
        rgb_img = np.stack([bg_slice, bg_slice, bg_slice], axis=-1)
        
        tc_mask = mask_slice[0]
        wt_mask = mask_slice[1]
        et_mask = mask_slice[2]
        
        alpha = 0.5
        rgb_img[tc_mask == 1] = rgb_img[tc_mask == 1] * (1-alpha) + np.array([255, 0, 0]) * alpha
        rgb_img[wt_mask == 1] = rgb_img[wt_mask == 1] * (1-alpha) + np.array([0, 255, 0]) * alpha
        rgb_img[et_mask == 1] = rgb_img[et_mask == 1] * (1-alpha) + np.array([0, 100, 255]) * alpha
        
        pil_img = Image.fromarray(rgb_img.astype(np.uint8))
        buffered = io.BytesIO()
        pil_img.save(buffered, format="JPEG")
        slices_b64.append("data:image/jpeg;base64," + base64.b64encode(buffered.getvalue()).decode("utf-8"))
        
        raw_rgb = np.stack([bg_slice, bg_slice, bg_slice], axis=-1)
        raw_pil = Image.fromarray(raw_rgb.astype(np.uint8))
        raw_buf = io.BytesIO()
        raw_pil.save(raw_buf, format="JPEG")
        raw_slices_b64.append("data:image/jpeg;base64," + base64.b64encode(raw_buf.getvalue()).decode("utf-8"))

    shutil.rmtree(temp_dir)
    return {"slices": slices_b64, "raw_slices": raw_slices_b64, "z_dim": Z_dim}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
