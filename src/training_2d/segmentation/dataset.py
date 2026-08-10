import glob
import os

import albumentations as A
import cv2
import numpy as np
import pytorch_lightning as pl
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset


def get_segmentation_transforms() -> tuple:
    val_transform = A.Compose(
        [
            A.Resize(224, 224),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )
    return None, val_transform


class BrainSegmentationDataset(Dataset):
    def __init__(self, data_dir: str, split_dir: str, transform=None) -> None:
        self.images_dir = os.path.join(data_dir, split_dir, "images")
        self.masks_dir = os.path.join(data_dir, split_dir, "masks")
        self.transform = transform
        self.image_paths = sorted(glob.glob(os.path.join(self.images_dir, "*.png")))

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple:
        img_path = self.image_paths[idx]
        mask_path = os.path.join(self.masks_dir, os.path.basename(img_path))

        # Read image in grayscale and convert to RGB (3 channels) for EfficientNet
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

        # Read mask
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        # Binarize mask to 0 and 1
        mask = (mask > 127).astype(np.float32)

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]

        # Add channel dimension to mask -> [1, H, W]
        mask = mask.unsqueeze(0)

        return image, mask


class BrainSegmentationDataModule(pl.LightningDataModule):
    def __init__(self, config: dict) -> None:
        super().__init__()
        self.config = config
        self.data_dir = config["dataset"]["data_dir"]
        self.train_dir = config["dataset"]["train_dir"]
        self.val_dir = config["dataset"]["val_dir"]
        self.test_dir = config["dataset"]["test_dir"]
        self.batch_size = config["training"]["batch_size"]
        self.num_workers = config["dataset"]["num_workers"]
        self.pin_memory = config["dataset"].get("pin_memory", True)
        self.persistent_workers = config["dataset"].get("persistent_workers", True)
        self.prefetch_factor = config["dataset"].get("prefetch_factor", 2)

        img_size = config["dataset"]["image_size"][0]
        aug = config.get("augmentations", {})

        self.train_transform = A.Compose(
            [
                A.Resize(img_size, img_size),
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(p=aug.get("brightness_contrast_p", 0.2)),
                A.ElasticTransform(p=aug.get("elastic_transform_p", 0.3)),
                A.Affine(
                    translate_percent=aug.get("affine_translate", [-0.05, 0.05]),
                    scale=aug.get("affine_scale", [0.95, 1.05]),
                    rotate=aug.get("affine_rotate", [-15, 15]),
                    p=aug.get("affine_p", 0.5),
                ),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ]
        )

        self.val_transform = A.Compose(
            [
                A.Resize(img_size, img_size),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ]
        )

    def setup(self, stage: str = None) -> None:
        if stage == "fit" or stage is None:
            self.train_dataset = BrainSegmentationDataset(
                self.data_dir, self.train_dir, transform=self.train_transform
            )
            self.val_dataset = BrainSegmentationDataset(
                self.data_dir, self.val_dir, transform=self.val_transform
            )
        if stage == "test" or stage is None:
            self.test_dataset = BrainSegmentationDataset(
                self.data_dir, self.test_dir, transform=self.val_transform
            )

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
            prefetch_factor=self.prefetch_factor,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
            prefetch_factor=self.prefetch_factor,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
            prefetch_factor=self.prefetch_factor,
        )
