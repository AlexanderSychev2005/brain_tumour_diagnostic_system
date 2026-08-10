import os
import yaml
import pytorch_lightning as pl
from dataset import BrainSegmentationDataModule
from lightning_module import SegmentationLightningModule


def evaluate():
    config_path = os.path.join(os.path.dirname(__file__), "config.yaml")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    datamodule = BrainSegmentationDataModule(config)
    datamodule.setup(stage="test")

    # Find best checkpoint
    import glob

    ckpt_dir = "logs/segmentation/*/version_0/checkpoints/*.ckpt"
    checkpoints = glob.glob(ckpt_dir)
    # Sort by modification time to get the latest
    checkpoints.sort(key=os.path.getmtime)
    best_ckpt = checkpoints[-1]

    print(f"Evaluating checkpoint: {best_ckpt}")

    model = SegmentationLightningModule.load_from_checkpoint(best_ckpt)
    trainer = pl.Trainer(accelerator="auto", devices="auto", precision="16-mixed")

    trainer.test(model, datamodule=datamodule)


if __name__ == "__main__":
    evaluate()
