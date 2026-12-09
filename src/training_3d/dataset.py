import os
from glob import glob
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Spacingd,
    Orientationd,
    NormalizeIntensityd,
    CropForegroundd,
    RandCropByPosNegLabeld,
    RandSpatialCropd,
    RandFlipd,
    RandScaleIntensityd,
    RandShiftIntensityd,
    SpatialPadd,
    ToTensord,
    ConcatItemsd,
    MapTransform,
)
from monai.data import CacheDataset, DataLoader
import json
import torch
import pytorch_lightning as pl


class BratsPedLabelsd(MapTransform):
    """BraTS-PEDs v1 labels: 1 ET, 2 NET, 3 CC, 4 ED -> channels TC, WT, ET.

    MONAI's ConvertToMultiChannelBasedOnBratsClassesd assumes the adult scheme (ET = 4),
    which turned the old "ET" channel into edema.
    """

    def __call__(self, data):
        d = dict(data)
        for k in self.key_iterator(d):
            x = d[k]
            d[k] = torch.cat([(x == 1) | (x == 2) | (x == 3), x > 0, x == 1]).float()
        return d


def get_brats_data_dicts(root, subject_ids):
    """Builds the modality-path dicts for the given subject folders under root."""
    data_dicts = []

    for subject_id in subject_ids:
        # e.g., BraTS-PED-00001-000
        subject_dir = os.path.join(root, subject_id)

        t1c = os.path.join(subject_dir, f"{subject_id}-t1c.nii.gz")
        t1n = os.path.join(subject_dir, f"{subject_id}-t1n.nii.gz")
        t2w = os.path.join(subject_dir, f"{subject_id}-t2w.nii.gz")
        t2f = os.path.join(subject_dir, f"{subject_id}-t2f.nii.gz")
        seg = os.path.join(subject_dir, f"{subject_id}-seg.nii.gz")
        
        # Only add if all files exist
        if all(os.path.exists(p) for p in [t1c, t1n, t2w, t2f, seg]):
            data_dicts.append({
                "t1c": t1c, "t1n": t1n, "t2w": t2w, "t2f": t2f,
                "label": seg
            })
    return data_dicts

def get_transforms(spatial_size=(96, 96, 96), is_train=True):
    keys = ["t1c", "t1n", "t2w", "t2f", "label"]
    img_keys = ["t1c", "t1n", "t2w", "t2f"]
    
    transforms = [
        LoadImaged(keys=keys),
        EnsureChannelFirstd(keys=keys),
        
        # Convert the BraTS-PEDs label into 3 channels (TC, WT, ET)
        BratsPedLabelsd(keys=["label"]),
        
        # Stack the 4 modalities into a single 4-channel image
        ConcatItemsd(keys=img_keys, name="image", dim=0),
        
        # Now we only care about 'image' and 'label'
        Spacingd(keys=["image", "label"], pixdim=(1.0, 1.0, 1.0), mode=("bilinear", "nearest")),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        # Crop away background
        CropForegroundd(keys=["image", "label"], source_key="image"),
        # Normalize non-zero pixels
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
    ]

    if is_train:
        transforms.extend([
            # small foreground crops can be smaller than the patch
            SpatialPadd(keys=["image", "label"], spatial_size=spatial_size),
            # 3D Cropping is absolutely necessary to fit in VRAM
            RandCropByPosNegLabeld(
                keys=["image", "label"],
                label_key="label",
                spatial_size=spatial_size,
                pos=1,
                neg=1,
                num_samples=2, # Extracts 2 crops per volume
                image_key="image",
                image_threshold=0,
            ),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
            # per-channel intensity scale 0.9-1.1 and shift +-0.1 std, as in the paper
            RandScaleIntensityd(keys="image", factors=0.1, prob=1.0, channel_wise=True),
            RandShiftIntensityd(keys="image", offsets=0.1, prob=1.0, channel_wise=True),
        ])
    else:
        # For validation, we typically evaluate on the whole volume using Sliding Window Inference
        pass

    transforms.append(ToTensord(keys=["image", "label"]))
    return Compose(transforms)


class BraTSDataModule(pl.LightningDataModule):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.root = config['data']['root']
        self.split_file = config['data']['split_file']
        self.batch_size = config['data']['batch_size']
        self.num_workers = config['data']['num_workers']
        self.spatial_size = tuple(config['data']['spatial_size'])
        self.cache_rate = config['data'].get('cache_rate', 1.0)
        self.cache_workers = config['data'].get('cache_workers', self.num_workers)
        
    def setup(self, stage=None):
        with open(self.split_file, encoding='utf-8') as f:
            split = json.load(f)
        self.train_dicts = get_brats_data_dicts(self.root, split['train'])
        self.val_dicts = get_brats_data_dicts(self.root, split['val'])
        self.test_dicts = get_brats_data_dicts(self.root, split['test'])
        
        print(f"Train: {len(self.train_dicts)}, Val: {len(self.val_dicts)}, Test: {len(self.test_dicts)}")
        
        if stage == "fit" or stage is None:
            train_transforms = get_transforms(self.spatial_size, is_train=True)
            val_transforms = get_transforms(self.spatial_size, is_train=False)
            
            self.train_ds = CacheDataset(
                data=self.train_dicts, transform=train_transforms,
                cache_rate=self.cache_rate, num_workers=self.cache_workers
            )
            self.val_ds = CacheDataset(
                data=self.val_dicts, transform=val_transforms,
                cache_rate=self.cache_rate, num_workers=self.cache_workers
            )
            
        if stage == "test" or stage is None:
            test_transforms = get_transforms(self.spatial_size, is_train=False)
            self.test_ds = CacheDataset(
                data=self.test_dicts, transform=test_transforms,
                cache_rate=self.cache_rate, num_workers=self.cache_workers
            )
        
    def _loader(self, dataset, train):
        kwargs = {}
        if self.num_workers > 0:
            # Python 3.14 defaults to forkserver, which cannot hand the cached tensors to the workers ("too many fds")
            kwargs = dict(multiprocessing_context="fork", persistent_workers=True, prefetch_factor=2)
        # whole validation volumes differ in size after CropForeground, so they go one at a time
        return DataLoader(dataset, batch_size=self.batch_size if train else 1, shuffle=train, drop_last=train,
                          num_workers=self.num_workers, pin_memory=True, **kwargs)

    def train_dataloader(self):
        return self._loader(self.train_ds, train=True)

    def val_dataloader(self):
        return self._loader(self.val_ds, train=False)

    def test_dataloader(self):
        return self._loader(self.test_ds, train=False)
