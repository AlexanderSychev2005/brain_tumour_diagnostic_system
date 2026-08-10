import os
import shutil

import kagglehub


def download_and_extract():
    print("Downloading dataset using kagglehub...")
    path = kagglehub.dataset_download("masoudnickparvar/brain-tumor-mri-dataset")
    print("Path to cached dataset files:", path)

    target_dir = "dataset"
    if not os.path.exists(target_dir):
        print(f"Copying files from cache to local '{target_dir}' directory...")
        shutil.copytree(path, target_dir)
        print(f"Dataset successfully copied to '{target_dir}/'.")
    else:
        print(f"Local '{target_dir}' directory already exists. Skipping copy.")


if __name__ == "__main__":
    download_and_extract()
