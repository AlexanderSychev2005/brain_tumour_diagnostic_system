import os
from datetime import datetime

import pytorch_lightning as pl
import torch
import yaml
from lightning_module import BrainTumorLightningModule
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger

from dataset import BrainTumorDataModule


def train():
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    if "trainer" in config and "matmul_precision" in config["trainer"]:
        torch.set_float32_matmul_precision(config["trainer"]["matmul_precision"])

    exp_name = config.get("experiment_name", "experiment")
    model_name = config["training"]["model"]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{exp_name}_{model_name}_{timestamp}"

    # Init DataModule
    datamodule = BrainTumorDataModule(config)
    datamodule.setup(stage="fit")

    num_classes = len(datamodule.classes)

    # Init LightningModule
    model = BrainTumorLightningModule(
        config=config,
        num_classes=num_classes,
        class_weights=datamodule.class_weights,
        classes=datamodule.classes,
    )

    # Logger
    logger = TensorBoardLogger(save_dir="logs", name=run_name)

    # Save config for reproducibility
    os.makedirs(logger.log_dir, exist_ok=True)
    with open(os.path.join(logger.log_dir, "config.yaml"), "w") as f:
        yaml.dump(config, f)

    # Callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath=os.path.join(logger.log_dir, "checkpoints"),
        filename="best-{epoch:02d}-{val_loss:.4f}",
        save_top_k=1,
        monitor="val_loss",
        mode="min",
    )

    early_stop_callback = EarlyStopping(
        monitor="val_loss",
        min_delta=0.00,
        patience=config["training"]["patience"],
        verbose=True,
        mode="min",
    )

    # Trainer
    trainer = pl.Trainer(
        max_epochs=config["training"]["epochs"],
        logger=logger,
        callbacks=[checkpoint_callback, early_stop_callback],
        accelerator=config.get("trainer", {}).get("accelerator", "auto"),
        devices=config.get("trainer", {}).get("devices", "auto"),
        precision=config.get("trainer", {}).get("precision", "32-true"),
    )

    # Train
    print(f"Starting training for {run_name}...")
    trainer.fit(model, datamodule=datamodule)

    print(
        f"Training complete. Best checkpoint saved at {checkpoint_callback.best_model_path}"
    )


if __name__ == "__main__":
    train()
