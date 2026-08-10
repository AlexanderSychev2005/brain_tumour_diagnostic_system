import os
import argparse
import yaml
import pytorch_lightning as pl

from dataset import BraTSDataModule
from model import get_model
from lightning_module import BraTSLightningModule

def main():
    parser = argparse.ArgumentParser(description="Test 3D BraTS Segmentation Model")
    parser.add_argument("--ckpt_path", type=str, required=True, help="Path to the trained checkpoint (.ckpt file)")
    parser.add_argument("--config_path", type=str, default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()

    # Load config
    config_full_path = os.path.join(os.path.dirname(__file__), args.config_path)
    with open(config_full_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    print(f"Loading checkpoint from {args.ckpt_path}...")
    
    # Init data module
    # Local testing usually means we have decent RAM but smaller GPU, 
    # adjust if needed, but data module will respect config.
    data_module = BraTSDataModule(config)
    data_module.setup(stage="test")

    # Init model
    model = get_model(config)
    
    # Load lightning module from checkpoint
    lightning_module = BraTSLightningModule.load_from_checkpoint(
        checkpoint_path=args.ckpt_path,
        model=model,
        config=config
    )
    
    # Init trainer
    # We use 1 GPU if available, else CPU
    trainer = pl.Trainer(
        accelerator="auto",
        devices=1,
        logger=False,
    )
    
    print("\nStarting Evaluation on Test Set...")
    trainer.test(model=lightning_module, datamodule=data_module)

if __name__ == "__main__":
    main()
