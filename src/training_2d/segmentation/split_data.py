import os
import glob
import shutil
import random
from tqdm import tqdm


def split_data():
    source_images_dir = "dataset/segmentation/images"
    source_masks_dir = "dataset/segmentation/masks"

    base_dir = "dataset/segmentation"
    splits = ["train", "val", "test"]
    ratios = [0.7, 0.15, 0.15]

    for split in splits:
        os.makedirs(os.path.join(base_dir, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(base_dir, split, "masks"), exist_ok=True)

    image_paths = sorted(glob.glob(os.path.join(source_images_dir, "*.png")))
    if not image_paths:
        print(f"No images found in {source_images_dir}. Maybe already split?")
        return

    # Shuffle for random split
    random.seed(42)
    random.shuffle(image_paths)

    total = len(image_paths)
    train_end = int(ratios[0] * total)
    val_end = train_end + int(ratios[1] * total)

    train_paths = image_paths[:train_end]
    val_paths = image_paths[train_end:val_end]
    test_paths = image_paths[val_end:]

    def move_files(paths, split):
        print(f"Moving {len(paths)} files to {split}...")
        for img_path in tqdm(paths):
            filename = os.path.basename(img_path)
            mask_path = os.path.join(source_masks_dir, filename)

            dest_img = os.path.join(base_dir, split, "images", filename)
            dest_mask = os.path.join(base_dir, split, "masks", filename)

            shutil.move(img_path, dest_img)
            shutil.move(mask_path, dest_mask)

    move_files(train_paths, "train")
    move_files(val_paths, "val")
    move_files(test_paths, "test")

    # Clean up empty source directories
    try:
        os.rmdir(source_images_dir)
        os.rmdir(source_masks_dir)
    except OSError:
        pass

    print("Data splitting complete!")


if __name__ == "__main__":
    split_data()
