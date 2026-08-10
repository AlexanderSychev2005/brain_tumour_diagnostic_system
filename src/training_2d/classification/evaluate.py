import argparse
import os

import matplotlib.pyplot as plt
import pytorch_lightning as pl
import seaborn as sns
import yaml
from lightning_module import BrainTumorLightningModule
from sklearn.metrics import classification_report, confusion_matrix

from dataset import BrainTumorDataModule


def evaluate(checkpoint_path):
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    datamodule = BrainTumorDataModule(config)
    datamodule.setup(stage="test")

    num_classes = len(datamodule.classes)

    model = BrainTumorLightningModule.load_from_checkpoint(
        checkpoint_path,
        config=config,
        num_classes=num_classes,
        classes=datamodule.classes,
        strict=False,
    )

    trainer = pl.Trainer(accelerator="auto", devices="auto")

    print(f"Testing model from checkpoint: {checkpoint_path}")
    results = trainer.test(model, datamodule=datamodule)

    model.eval()
    device = model.device
    all_preds = []
    all_labels = []

    import torch
    from tqdm import tqdm

    test_loader = datamodule.test_dataloader()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc="Generating Confusion Matrix"):
            inputs = inputs.to(device)
            outputs = model(inputs)
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    print("\nClassification Report")
    print(classification_report(all_labels, all_preds, target_names=datamodule.classes))

    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=datamodule.classes,
        yticklabels=datamodule.classes,
    )
    plt.title(f"Confusion Matrix - {config['training']['model']}")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()

    os.makedirs("results", exist_ok=True)
    cm_path = os.path.join(
        "results", f"confusion_matrix_{config['training']['model']}.png"
    )
    plt.savefig(cm_path)
    print(f"Saved confusion matrix to {cm_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Path to model checkpoint (.ckpt)"
    )
    args = parser.parse_args()

    evaluate(args.checkpoint)
