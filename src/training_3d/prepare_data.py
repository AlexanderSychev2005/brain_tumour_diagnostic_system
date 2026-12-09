"""Download BraTS-PED train (Hugging Face mirror), check the mask labels, write a patient-level split."""
import argparse
import json
import os
import random

REPO = "Spirit-26/BraTS-2024-Complete"  # unofficial mirror of the TCIA BraTS-PEDs v1 data
FILES = ("t1c", "t1n", "t2w", "t2f", "seg")


def make_split(subjects, seed=42, fractions=(0.8, 0.1, 0.1)):
    """Splits by patient (BraTS-PED-00004-000 -> BraTS-PED-00004), so follow-up scans never leak across sets."""
    patients = {}
    for s in subjects:
        patients.setdefault(s.rsplit("-", 1)[0], []).append(s)
    ids = sorted(patients)
    random.Random(seed).shuffle(ids)
    n_train, n_val = round(len(ids) * fractions[0]), round(len(ids) * fractions[1])
    parts = {"train": ids[:n_train], "val": ids[n_train:n_train + n_val], "test": ids[n_train + n_val:]}
    return {k: sorted(s for p in v for s in patients[p]) for k, v in parts.items()}


def check_labels(root, subjects):
    """BratsPedLabelsd assumes 1 ET, 2 NET, 3 CC, 4 ED. Fail loudly if the masks look different."""
    import nibabel as nib
    import numpy as np

    values = set()
    for s in subjects:
        values |= set(np.unique(np.asarray(nib.load(f"{root}/{s}/{s}-seg.nii.gz").dataobj)).astype(int).tolist())
    print("label values found in all masks:", sorted(values))
    if not values <= {0, 1, 2, 3, 4} or 4 not in values:
        raise SystemExit("Unexpected labels: expected 0-4 with 4 = edema. Do not train, fix BratsPedLabelsd first.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--split_file", default="data/split.json")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip_download", action="store_true")
    a = p.parse_args()

    if not a.skip_download:
        from huggingface_hub import snapshot_download
        snapshot_download(REPO, repo_type="dataset", local_dir=a.data_dir,
                          allow_patterns=["BraTS-PED/train/**", "BraTS-PED/*.tsv"])

    root = os.path.join(a.data_dir, "BraTS-PED", "train")
    subjects = sorted(d for d in os.listdir(root) if d.startswith("BraTS-PED-"))
    complete = [s for s in subjects if all(os.path.exists(f"{root}/{s}/{s}-{m}.nii.gz") for m in FILES)]
    print(f"{len(complete)} complete subjects of {len(subjects)} folders")
    assert len(complete) == len(subjects), "some subjects are missing files, download again"

    check_labels(root, complete)
    split = make_split(complete, a.seed)
    with open(a.split_file, "w", encoding="utf-8") as f:
        json.dump(split, f, indent=1)
    print({k: len(v) for k, v in split.items()}, "->", a.split_file)


if __name__ == "__main__":
    main()
