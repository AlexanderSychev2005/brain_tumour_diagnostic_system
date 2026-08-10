import os
import glob
import yaml
import pytorch_lightning as pl
from dataset import BraTSDataModule
from model import get_model
from lightning_module import BraTSLightningModule

def main():
    config_path = os.path.join(os.path.dirname(__file__), "config.yaml")
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # Initialize data module
    data_module = BraTSDataModule(config)
    data_module.setup(stage="test")
    model = get_model(config)

    # Find checkpoints
    dirs = ["3D_Segmentation_checkpoints", "3D_Segmentation_checkpoints_new"]
    ckpt_paths = []
    for d in dirs:
        ckpt_paths.extend(glob.glob(f"{d}/*.ckpt"))
    
    ckpt_paths.sort()
    
    results_md = "# Checkpoint Test Results\n\n| Checkpoint | Test Loss | Test Mean Dice |\n|---|---|---|\n"

    for ckpt in ckpt_paths:
        print(f"Testing {ckpt}...")
        lightning_module = BraTSLightningModule.load_from_checkpoint(
            checkpoint_path=ckpt,
            model=model,
            config=config
        )
        trainer = pl.Trainer(accelerator="auto", devices=1, logger=False)
        test_results = trainer.test(model=lightning_module, datamodule=data_module)
        
        if test_results:
            loss = test_results[0].get("test_loss", 0.0)
            dice = test_results[0].get("test_mean_dice", 0.0)
            results_md += f"| `{os.path.basename(ckpt)}` | {loss:.4f} | **{dice:.4f}** |\n"
        else:
            results_md += f"| `{os.path.basename(ckpt)}` | Error | Error |\n"

    with open("checkpoints_results.md", "w", encoding='utf-8') as f:
        f.write(results_md)
    print("Done! Results written to checkpoints_results.md")

if __name__ == "__main__":
    main()
