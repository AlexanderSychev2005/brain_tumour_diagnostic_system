import argparse
import os
import yaml
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from dataset import BraTSDataModule
from model import get_model
from lightning_module import BraTSLightningModule

def main():
    parser = argparse.ArgumentParser(description="Train the 3D BraTS-PEDs model")
    parser.add_argument("--config", default=os.path.join(os.path.dirname(__file__), 'config.yaml'))
    config_path = parser.parse_args().config
    torch.set_float32_matmul_precision('high')  # fp32 matmuls (VAE head, losses) use tensor cores
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    print("Initializing DataModule...")
    data_module = BraTSDataModule(config)
    
    print("Initializing Model...")
    model = get_model(config)
    lightning_module = BraTSLightningModule(model, config)
    
    ckpt_dir = config['training'].get('checkpoint_dir', 'checkpoints')
    log_dir = config['training'].get('log_dir', 'logs')
    
    # Setup Callbacks
    checkpoint_callback = ModelCheckpoint(
        monitor="val_mean_dice",
        dirpath=ckpt_dir,
        filename="brats-3d-{epoch:02d}-{val_mean_dice:.4f}",
        save_top_k=3,
        mode="max",
        save_last=True,
    )
    lr_monitor = LearningRateMonitor(logging_interval='step')
    
    # Initialize Trainer
    print("Initializing Trainer...")
    trainer = pl.Trainer(
        default_root_dir=log_dir,
        max_epochs=config['training']['max_epochs'],
        accelerator=config['training']['accelerator'],
        devices=config['training']['devices'],
        precision=config['training'].get('precision', '32-true'),
        check_val_every_n_epoch=config['training'].get('val_every', 1),
        callbacks=[checkpoint_callback, lr_monitor],
        log_every_n_steps=5,
        # For fast testing on local machine, you can pass limit_train_batches=1 etc.
        # fast_dev_run=True, 
    )
    
    ckpt_path = None
    last_ckpt_path = os.path.join(ckpt_dir, "last.ckpt")
    if os.path.exists(last_ckpt_path):
        ckpt_path = last_ckpt_path
        print(f"🔥 Found checkpoint {ckpt_path}. Resuming training from the exact last step! 🔥")
    else:
        print("🌱 No checkpoint found. Starting training from scratch! 🌱")

    trainer.fit(lightning_module, datamodule=data_module, ckpt_path=ckpt_path)

if __name__ == "__main__":
    main()
