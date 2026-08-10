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
    ToTensord,
    ConcatItemsd,
    MapTransform,
    ConvertToMultiChannelBasedOnBratsClassesd
)
from monai.data import CacheDataset, DataLoader
import pytorch_lightning as pl

def get_brats_data_dicts(dataset_dir):
    """
    Finds all subject folders in the training directory and constructs 
    the dictionary of modality paths.
    """
    subject_dirs = sorted(glob(os.path.join(dataset_dir, "BraTS-PED-*")))
    data_dicts = []
    
    for subject_dir in subject_dirs:
        # e.g., BraTS-PED-00001-000
        subject_id = os.path.basename(subject_dir)
        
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
        
        # Convert BraTS label into 3 channels (TC, WT, ET)
        ConvertToMultiChannelBasedOnBratsClassesd(keys=["label"]),
        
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
        self.train_dir = config['data']['train_dir']
        self.val_dir = config['data']['val_dir']
        self.test_dir = config['data']['test_dir']
        self.batch_size = config['data']['batch_size']
        self.num_workers = config['data']['num_workers']
        self.spatial_size = tuple(config['data']['spatial_size'])
        self.cache_rate = config['data'].get('cache_rate', 1.0)
        
    def setup(self, stage=None):
        self.train_dicts = get_brats_data_dicts(self.train_dir)
        self.val_dicts = get_brats_data_dicts(self.val_dir)
        self.test_dicts = get_brats_data_dicts(self.test_dir)
        
        print(f"Train: {len(self.train_dicts)}, Val: {len(self.val_dicts)}, Test: {len(self.test_dicts)}")
        
        if stage == "fit" or stage is None:
            train_transforms = get_transforms(self.spatial_size, is_train=True)
            val_transforms = get_transforms(self.spatial_size, is_train=False)
            
            self.train_ds = CacheDataset(
                data=self.train_dicts, transform=train_transforms,
                cache_rate=self.cache_rate, num_workers=self.num_workers
            )
            self.val_ds = CacheDataset(
                data=self.val_dicts, transform=val_transforms,
                cache_rate=self.cache_rate, num_workers=self.num_workers
            )
            
        if stage == "test" or stage is None:
            test_transforms = get_transforms(self.spatial_size, is_train=False)
            self.test_ds = CacheDataset(
                data=self.test_dicts, transform=test_transforms,
                cache_rate=self.cache_rate, num_workers=self.num_workers
            )
        
    def train_dataloader(self):
        return DataLoader(self.train_ds, batch_size=self.batch_size, shuffle=True, 
                          num_workers=self.num_workers, drop_last=True)
        
    def val_dataloader(self):
        return DataLoader(self.val_ds, batch_size=self.batch_size, shuffle=False, 
                          num_workers=self.num_workers)

    def test_dataloader(self):
        return DataLoader(self.test_ds, batch_size=self.batch_size, shuffle=False, 
                          num_workers=self.num_workers)
