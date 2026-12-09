"""Synthetic end-to-end check of labels, split, data module and model. Run: python src/training_3d/test_pipeline.py"""
import json
import os
import tempfile

import nibabel as nib
import numpy as np
import onnxruntime as ort
import pytorch_lightning as pl
import yaml

from dataset import BraTSDataModule
from export_onnx import export_to_onnx
from lightning_module import BraTSLightningModule
from model import get_model
from prepare_data import FILES, check_labels, make_split

CONFIG = {
    "data": {"cache_rate": 0.0, "batch_size": 2, "num_workers": 0, "spatial_size": [32, 48, 32]},  # 48 > the 40 voxel volumes: exercises padding
    "model": {"init_filters": 8, "use_vae": True, "vae_weight": 0.1, "in_channels": 4, "out_channels": 3},
    "training": {"learning_rate": 1e-4, "weight_decay": 1e-5, "max_epochs": 3},
}


def write_subject(root, name, rng):
    os.makedirs(f"{root}/{name}")
    for m in FILES:
        if m == "seg":
            vol = np.zeros((40, 40, 40), np.uint8)
            vol[10:30, 10:30, 10:30] = 4   # edema
            vol[14:26, 14:26, 14:26] = 2   # non-enhancing
            vol[18:22, 18:22, 18:22] = 1   # enhancing
            vol[15:17, 15:17, 15:17] = 3   # cyst
        else:
            vol = rng.random((40, 40, 40), dtype=np.float32) + 0.1
        nib.save(nib.Nifti1Image(vol, np.eye(4)), f"{root}/{name}/{name}-{m}.nii.gz")


def main():
    rng = np.random.default_rng(0)
    names = [f"BraTS-PED-{i:05d}-{t:03d}" for i in range(1, 11) for t in (0, 1 if i % 3 == 0 else 0)]
    names = sorted(set(names))

    split = make_split(names)
    patient = lambda s: s.rsplit("-", 1)[0]
    sets = {k: {patient(s) for s in v} for k, v in split.items()}
    assert sets["train"].isdisjoint(sets["val"]) and sets["train"].isdisjoint(sets["test"]) and sets["val"].isdisjoint(sets["test"])
    assert sorted(sum(split.values(), [])) == names

    with tempfile.TemporaryDirectory() as tmp:
        root = f"{tmp}/BraTS-PED/train"
        for n in names:
            write_subject(root, n, rng)
        check_labels(root, names)
        split_file = f"{tmp}/split.json"
        with open(split_file, "w") as f:
            json.dump(split, f)

        config = {**CONFIG, "data": {**CONFIG["data"], "root": root, "split_file": split_file}}
        dm = BraTSDataModule(config)
        dm.setup("fit")
        batch = next(iter(dm.train_dataloader()))
        x, y = batch["image"], batch["label"]
        assert x.shape[1] == 4 and y.shape[1] == 3, (x.shape, y.shape)

        # TC = 1,2,3 | WT = 1..4 | ET = 1 -> nested volumes
        tc, wt, et = (y[0, c].sum().item() for c in range(3))
        assert et < tc < wt, (tc, wt, et)

        # one real fit/validate/test pass on CPU: VAE loss, polynomial schedule, per-region Dice, ONNX export
        module = BraTSLightningModule(get_model(config), config)
        trainer = pl.Trainer(fast_dev_run=1, accelerator="cpu", logger=False, enable_progress_bar=False)
        trainer.fit(module, datamodule=dm)
        result = trainer.test(module, datamodule=dm)[0]
        assert {"test_dice_tc", "test_dice_wt", "test_dice_et", "test_mean_dice"} <= set(result), result

        ckpt = f"{tmp}/m.ckpt"
        trainer.save_checkpoint(ckpt)
        cfg_path = f"{tmp}/config.yaml"
        with open(cfg_path, "w") as f:
            yaml.safe_dump(config, f)
        export_to_onnx(ckpt, cfg_path, f"{tmp}/m.onnx")
        out = ort.InferenceSession(f"{tmp}/m.onnx").run(None, {"input": x.numpy()[:1]})[0]
        assert out.shape == (1, 3, 32, 48, 32), out.shape
        print("OK: labels", (tc, wt, et), "test", {k: round(v, 3) for k, v in result.items()}, "onnx", out.shape)


if __name__ == "__main__":
    main()
