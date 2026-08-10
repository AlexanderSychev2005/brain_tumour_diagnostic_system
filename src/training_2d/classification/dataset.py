import os

import albumentations as A
import cv2
import numpy as np
import pytorch_lightning as pl
import torch
from albumentations.pytorch import ToTensorV2
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset


class BrainTumorDataset(Dataset):
    def __init__(self, root_dir: str, transform=None) -> None:
        self.root_dir = root_dir
        self.transform = transform
        self.classes = [
            d
            for d in sorted(os.listdir(root_dir))
            if os.path.isdir(os.path.join(root_dir, d))
        ]
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}

        self.image_paths = []
        self.labels = []

        for cls_name in self.classes:
            cls_dir = os.path.join(root_dir, cls_name)
            for img_name in os.listdir(cls_dir):
                if img_name.lower().endswith((".png", ".jpg", ".jpeg")):
                    self.image_paths.append(os.path.join(cls_dir, img_name))
                    self.labels.append(self.class_to_idx[cls_name])

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple:
        img_path = self.image_paths[idx]
        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Failed to read {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        label = self.labels[idx]

        if self.transform:
            augmented = self.transform(image=image)
            image = augmented["image"]

        return image, label


def get_transforms(config: dict, is_train: bool = True) -> A.Compose:
    image_size = config["dataset"].get("image_size", [224, 224])
    aug_cfg = config.get("augmentations", {})

    if is_train:
        return A.Compose(
            [
                A.Resize(height=image_size[0], width=image_size[1]),
                A.HorizontalFlip(p=0.5),
                A.Affine(
                    scale=aug_cfg.get("affine_scale", (0.95, 1.05)),
                    translate_percent=aug_cfg.get("affine_translate", (-0.05, 0.05)),
                    rotate=aug_cfg.get("affine_rotate", (-15, 15)),
                    p=aug_cfg.get("affine_p", 0.5),
                ),
                A.ElasticTransform(p=aug_cfg.get("elastic_transform_p", 0.3)),
                A.RandomBrightnessContrast(p=aug_cfg.get("brightness_contrast_p", 0.2)),
                A.HueSaturationValue(p=aug_cfg.get("hsv_p", 0.2)),
                A.CoarseDropout(
                    num_holes_range=aug_cfg.get("coarse_dropout_holes", (1, 8)),
                    hole_height_range=aug_cfg.get("coarse_dropout_height", (1, 16)),
                    hole_width_range=aug_cfg.get("coarse_dropout_width", (1, 16)),
                    p=aug_cfg.get("coarse_dropout_p", 0.3),
                ),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ]
        )
    else:
        return A.Compose(
            [
                A.Resize(height=image_size[0], width=image_size[1]),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ]
        )


class BrainTumorDataModule(pl.LightningDataModule):
    def __init__(self, config: dict) -> None:
        super().__init__()
        self.config = config
        self.data_dir = config["dataset"]["data_dir"]
        self.train_dir = os.path.join(self.data_dir, config["dataset"]["train_dir"])
        self.val_dir = os.path.join(self.data_dir, config["dataset"]["val_dir"])
        self.test_dir = os.path.join(self.data_dir, config["dataset"]["test_dir"])

        self.batch_size = config["training"]["batch_size"]
        self.num_workers = config["dataset"].get("num_workers", 0)
        self.pin_memory = config["dataset"].get("pin_memory", False)
        self.prefetch_factor = (
            config["dataset"].get("prefetch_factor", 2)
            if self.num_workers > 0
            else None
        )
        self.persistent_workers = (
            config["dataset"].get("persistent_workers", False)
            if self.num_workers > 0
            else False
        )

        self.class_weights = None
        self.classes = []

    def setup(self, stage: str = None) -> None:
        if stage == "fit" or stage is None:
            self.train_dataset = BrainTumorDataset(
                self.train_dir, transform=get_transforms(self.config, is_train=True)
            )
            self.val_dataset = BrainTumorDataset(
                self.val_dir, transform=get_transforms(self.config, is_train=False)
            )
            self.classes = self.train_dataset.classes

            labels = self.train_dataset.labels
            weights = compute_class_weight(
                class_weight="balanced", classes=np.unique(labels), y=labels
            )
            self.class_weights = torch.tensor(weights, dtype=torch.float32)

        if stage == "test" or stage is None:
            self.test_dataset = BrainTumorDataset(
                self.test_dir, transform=get_transforms(self.config, is_train=False)
            )
            self.classes = self.test_dataset.classes

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            prefetch_factor=self.prefetch_factor,
            persistent_workers=self.persistent_workers,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            prefetch_factor=self.prefetch_factor,
            persistent_workers=self.persistent_workers,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            prefetch_factor=self.prefetch_factor,
            persistent_workers=self.persistent_workers,
        )
