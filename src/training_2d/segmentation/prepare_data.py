import os
import glob
import h5py
import numpy as np
import cv2
from tqdm import tqdm


def process_mat_file(filepath, output_dir_img, output_dir_mask):
    filename = os.path.basename(filepath)
    file_id = filename.split(".")[0]

    try:
        with h5py.File(filepath, "r") as f:
            # h5py reads arrays transposed compared to standard MATLAB
            # Extract image
            image = np.array(f["cjdata"]["image"])
            # Normalize to 0-255
            image_normalized = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
            image_uint8 = image_normalized.astype(np.uint8)

            # Extract mask
            mask = np.array(f["cjdata"]["tumorMask"])
            mask_uint8 = (mask * 255).astype(np.uint8)

            # Save
            cv2.imwrite(os.path.join(output_dir_img, f"{file_id}.png"), image_uint8)
            cv2.imwrite(os.path.join(output_dir_mask, f"{file_id}.png"), mask_uint8)

    except Exception as e:
        print(f"Error processing {filepath}: {e}")


if __name__ == "__main__":
    source_dir = "1512427/extracted"
    output_dir_img = "dataset/segmentation/images"
    output_dir_mask = "dataset/segmentation/masks"

    os.makedirs(output_dir_img, exist_ok=True)
    os.makedirs(output_dir_mask, exist_ok=True)

    mat_files = glob.glob(os.path.join(source_dir, "*.mat"))
    print(f"Found {len(mat_files)} .mat files.")

    for mf in tqdm(mat_files):
        process_mat_file(mf, output_dir_img, output_dir_mask)
