import os
import shutil

from sklearn.model_selection import train_test_split
from tqdm import tqdm


def split_dataset(source_dir, target_dir, val_size=0.2, random_state=42):
    """
    Splits a dataset into train, val, and test.
    Assumes source_dir has 'Train' and 'Test' subfolders, and inside them are class folders.
    """
    source_train_dir = os.path.join(source_dir, "Train")
    source_test_dir = os.path.join(source_dir, "Test")

    target_train_dir = os.path.join(target_dir, "train")
    target_val_dir = os.path.join(target_dir, "val")
    target_test_dir = os.path.join(target_dir, "test")

    os.makedirs(target_train_dir, exist_ok=True)
    os.makedirs(target_val_dir, exist_ok=True)
    os.makedirs(target_test_dir, exist_ok=True)

    # 1. Split Train into Train and Val
    print("Splitting Train into Train and Val...")
    classes = os.listdir(source_train_dir)
    for cls in classes:
        cls_dir = os.path.join(source_train_dir, cls)
        if not os.path.isdir(cls_dir):
            continue

        images = os.listdir(cls_dir)
        train_imgs, val_imgs = train_test_split(
            images, test_size=val_size, random_state=random_state
        )

        # Create target class dirs
        os.makedirs(os.path.join(target_train_dir, cls), exist_ok=True)
        os.makedirs(os.path.join(target_val_dir, cls), exist_ok=True)

        # Copy Train
        for img in tqdm(train_imgs, desc=f"Train - {cls}"):
            shutil.copy(
                os.path.join(cls_dir, img), os.path.join(target_train_dir, cls, img)
            )

        # Copy Val
        for img in tqdm(val_imgs, desc=f"Val - {cls}"):
            shutil.copy(
                os.path.join(cls_dir, img), os.path.join(target_val_dir, cls, img)
            )

    # 2. Copy Test to Test
    print("Copying Test...")
    classes = os.listdir(source_test_dir)
    for cls in classes:
        cls_dir = os.path.join(source_test_dir, cls)
        if not os.path.isdir(cls_dir):
            continue

        images = os.listdir(cls_dir)
        os.makedirs(os.path.join(target_test_dir, cls), exist_ok=True)

        for img in tqdm(images, desc=f"Test - {cls}"):
            shutil.copy(
                os.path.join(cls_dir, img), os.path.join(target_test_dir, cls, img)
            )


if __name__ == "__main__":
    source_dataset = "Epic and CSCR hospital Dataset"
    target_dataset = "dataset_split"

    print(f"Splitting '{source_dataset}' into '{target_dataset}'...")
    split_dataset(source_dataset, target_dataset)
    print("Dataset split successfully!")
