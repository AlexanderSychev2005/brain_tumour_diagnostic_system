"""Checks the 3D endpoint on a synthetic head with a fake flip-equivariant 'model'. Run: python backend/test_api.py"""
import base64
import io
import os
import shutil
import tempfile

import nibabel as nib
import numpy as np
import torch
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_DIR = tempfile.mkdtemp()
os.environ["MODEL_DIR"] = MODEL_DIR  # must be set before importing the api

from fastapi.testclient import TestClient  # noqa: E402
import api  # noqa: E402


class FakeSeg(torch.nn.Module):
    def forward(self, x):
        return x[:, :3] * 3  # bright voxels become 'tumour' in all three channels


def b64(s, dtype):
    return np.frombuffer(base64.b64decode(s), dtype=dtype)


def unit_checks():
    # old viewer bug: image rows were flipped but the mask was not. The marker must land on the same pixel.
    bg = np.zeros((6, 8), np.uint8); bg[4, 6] = 255
    mask = np.zeros((3, 6, 8), bool); mask[1, 4, 6] = True
    assert np.argwhere(api.orient(bg) > 0).tolist() == np.argwhere(api.orient(mask)[1]).tolist()

    # mirrored passes must be undone: a flip-equivariant model gives the same answer with 1 and 8 passes
    x = torch.randn(1, 4, 16, 16, 16)
    infer = lambda t: t[:, :3] * 3
    p1 = api.predict_probs(x, [infer], (16, 16, 16), 1)
    p8 = api.predict_probs(x, [infer], (16, 16, 16), 8)
    assert np.allclose(p1, p8, atol=1e-6)

    # mesh axes: anterior (+y) -> +z, patient right (+x) -> -x, uncertainty has one value per vertex
    mask = np.zeros((40, 40, 40), bool); mask[25:35, 28:38, 10:20] = True
    unc = np.random.rand(40, 40, 40)
    mesh = api.make_mesh(mask, np.array([19.5, 19.5, 19.5]), unc)
    v = b64(mesh["vertices"], "<f4").reshape(-1, 3)
    faces = b64(mesh["faces"], "<u4").reshape(-1, 3)
    assert len(v) == mesh["n_vertices"] and faces.max() < len(v) and len(b64(mesh["u"], np.uint8)) == len(v)
    assert v[:, 0].mean() < 0 and v[:, 2].mean() > 0 and v[:, 1].mean() < 0, v.mean(0)
    assert api.make_mesh(np.zeros((10, 10, 10), bool), np.zeros(3)) is None


def head(shift):
    """64x64x48 skull-stripped head with a bright blob in the anterior (high y) part."""
    g = np.mgrid[:64, :64, :48].astype(np.float32)
    brain = (((g[0] - 32) / 28) ** 2 + ((g[1] - 32) / 28) ** 2 + ((g[2] - 24) / 20) ** 2) < 1
    blob = ((g[0] - 32) ** 2 + (g[1] - 46) ** 2 + (g[2] - 24) ** 2) < 7 ** 2
    return np.where(brain, 100.0 + shift + 200.0 * blob, 0.0).astype(np.float32)


def integration_check():
    export = torch.onnx.export(FakeSeg(), torch.randn(1, 4, 32, 32, 32), os.path.join(MODEL_DIR, "segmentation_3d_fake.onnx"),
                               input_names=["input"], output_names=["output"], opset_version=14,
                               dynamic_axes={"input": {0: "b", 2: "x", 3: "y", 4: "z"}, "output": {0: "b", 2: "x", 3: "y", 4: "z"}})
    for name in os.listdir(os.path.join(ROOT, "models")):  # the 2D models, with their .onnx.data weights
        if name.startswith(("classification_model", "segmentation_model")):
            shutil.copy(os.path.join(ROOT, "models", name), MODEL_DIR)

    files = []
    for i, m in enumerate(("t1c", "t1n", "t2w", "t2f")):
        buf = io.BytesIO()
        path = os.path.join(MODEL_DIR, f"BraTS-PED-00001-000-{m}.nii.gz")
        nib.save(nib.Nifti1Image(head(i), np.eye(4)), path)
        files.append(("files", (os.path.basename(path), open(path, "rb"), "application/gzip")))

    with TestClient(api.app) as client:
        r = client.post("/predict/3d?tta=4", files=files)
        assert r.status_code == 200, r.text[:300]
        out = r.json()
        assert client.post("/predict/3d?tta=3", files=files).status_code == 400

    z = out["z_dim"]
    assert len(out["slices"]) == len(out["raw_slices"]) == len(out["unc_slices"]) == z
    assert out["tumor_detected"] and out["volumes_ml"]["wt"] > 0 and out["passes"] == 4
    assert out["meshes"]["brain"] and out["meshes"]["wt"]
    assert 0 <= out["mean_uncertainty"] <= 1

    # the blob sits at high y: the overlay must change pixels in the top half of the slice, not the bottom
    dec = lambda s: np.asarray(Image.open(io.BytesIO(base64.b64decode(s.split(",")[1]))).convert("RGB")).astype(int)
    diff = np.abs(dec(out["slices"][z // 2]) - dec(out["raw_slices"][z // 2])).sum(-1) > 40
    half = diff.shape[0] // 2
    assert diff[:half].sum() > 10 * max(diff[half:].sum(), 1), (diff[:half].sum(), diff[half:].sum())
    print("OK: slices", z, "| wt ml", out["volumes_ml"]["wt"], "| mean uncertainty", round(out["mean_uncertainty"], 3),
          "| wt mesh", out["meshes"]["wt"]["n_faces"], "faces")
    return out


if __name__ == "__main__":
    unit_checks()
    integration_check()
