import matplotlib.pyplot as plt
import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchmetrics import Accuracy, F1Score, Precision, Recall

from classification.model import get_model


def unnormalize(img_tensor: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(img_tensor.device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(img_tensor.device)
    img = img_tensor * std + mean
    img = torch.clamp(img, 0, 1)
    return img


def create_batch_figure(
    images: torch.Tensor,
    true_labels: torch.Tensor,
    pred_labels: torch.Tensor,
    classes: list,
) -> plt.Figure:
    images = unnormalize(images).cpu()
    true_labels = true_labels.cpu()
    pred_labels = pred_labels.cpu()

    batch_size = images.size(0)
    cols = 8
    rows = int(np.ceil(batch_size / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2.5))
    axes = axes.flatten()

    for i in range(len(axes)):
        if i < batch_size:
            img = images[i].permute(1, 2, 0).numpy()
            axes[i].imshow(img)
            t_label = classes[true_labels[i]]
            p_label = classes[pred_labels[i]]
            color = "green" if t_label == p_label else "red"
            axes[i].set_title(
                f"T:{t_label[:4]}\nP:{p_label[:4]}", color=color, fontsize=8
            )
        axes[i].axis("off")

    plt.tight_layout()
    return fig


class BrainTumorLightningModule(pl.LightningModule):
    def __init__(
        self,
        config: dict,
        num_classes: int,
        class_weights: torch.Tensor = None,
        classes: list = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["class_weights", "classes"])
        self.config = config
        self.num_classes = num_classes
        self.classes = classes

        self.model = get_model(num_classes=num_classes)

        weight = class_weights if class_weights is not None else None
        self.criterion = nn.CrossEntropyLoss(weight=weight)

        self.train_acc = Accuracy(task="multiclass", num_classes=num_classes)
        self.val_acc = Accuracy(task="multiclass", num_classes=num_classes)

        self.test_acc = Accuracy(task="multiclass", num_classes=num_classes)
        self.test_prec = Precision(
            task="multiclass", num_classes=num_classes, average="macro"
        )
        self.test_rec = Recall(
            task="multiclass", num_classes=num_classes, average="macro"
        )
        self.test_f1 = F1Score(
            task="multiclass", num_classes=num_classes, average="macro"
        )

        self.train_best_batch = {"loss": float("inf")}
        self.train_worst_batch = {"loss": -float("inf")}
        self.val_best_batch = {"loss": float("inf")}
        self.val_worst_batch = {"loss": -float("inf")}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def training_step(self, batch: tuple, batch_idx: int) -> torch.Tensor:
        inputs, labels = batch
        outputs = self(inputs)
        loss = self.criterion(outputs, labels)
        preds = torch.argmax(outputs, dim=1)

        self.train_acc(preds, labels)

        batch_loss = loss.item()
        self.log("Loss/train_step", batch_loss, on_step=True, on_epoch=False)
        self.log("Loss/train_epoch", loss, on_step=False, on_epoch=True)
        self.log("Accuracy/train_epoch", self.train_acc, on_step=False, on_epoch=True)

        if batch_loss < self.train_best_batch["loss"]:
            self.train_best_batch = {
                "loss": batch_loss,
                "images": inputs.detach(),
                "labels": labels.detach(),
                "preds": preds.detach(),
            }
        if batch_loss > self.train_worst_batch["loss"]:
            self.train_worst_batch = {
                "loss": batch_loss,
                "images": inputs.detach(),
                "labels": labels.detach(),
                "preds": preds.detach(),
            }

        return loss

    def on_train_epoch_end(self) -> None:
        if (
            self.classes
            and self.logger
            and hasattr(self.logger.experiment, "add_figure")
        ):
            if self.train_best_batch["loss"] != float("inf"):
                fig_best = create_batch_figure(
                    self.train_best_batch["images"],
                    self.train_best_batch["labels"],
                    self.train_best_batch["preds"],
                    self.classes,
                )
                self.logger.experiment.add_figure(
                    "Images/Train_Best_Batch", fig_best, self.current_epoch
                )
            if self.train_worst_batch["loss"] != -float("inf"):
                fig_worst = create_batch_figure(
                    self.train_worst_batch["images"],
                    self.train_worst_batch["labels"],
                    self.train_worst_batch["preds"],
                    self.classes,
                )
                self.logger.experiment.add_figure(
                    "Images/Train_Worst_Batch", fig_worst, self.current_epoch
                )

        self.train_best_batch = {"loss": float("inf")}
        self.train_worst_batch = {"loss": -float("inf")}

    def validation_step(self, batch: tuple, batch_idx: int) -> None:
        inputs, labels = batch
        outputs = self(inputs)
        loss = self.criterion(outputs, labels)
        preds = torch.argmax(outputs, dim=1)

        self.val_acc(preds, labels)

        batch_loss = loss.item()
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val_acc", self.val_acc, on_step=False, on_epoch=True, prog_bar=True)

        if batch_loss < self.val_best_batch["loss"]:
            self.val_best_batch = {
                "loss": batch_loss,
                "images": inputs.detach(),
                "labels": labels.detach(),
                "preds": preds.detach(),
            }
        if batch_loss > self.val_worst_batch["loss"]:
            self.val_worst_batch = {
                "loss": batch_loss,
                "images": inputs.detach(),
                "labels": labels.detach(),
                "preds": preds.detach(),
            }

    def on_validation_epoch_end(self) -> None:
        if (
            self.classes
            and self.logger
            and hasattr(self.logger.experiment, "add_figure")
        ):
            if self.val_best_batch["loss"] != float("inf"):
                fig_best = create_batch_figure(
                    self.val_best_batch["images"],
                    self.val_best_batch["labels"],
                    self.val_best_batch["preds"],
                    self.classes,
                )
                self.logger.experiment.add_figure(
                    "Images/Val_Best_Batch", fig_best, self.current_epoch
                )
            if self.val_worst_batch["loss"] != -float("inf"):
                fig_worst = create_batch_figure(
                    self.val_worst_batch["images"],
                    self.val_worst_batch["labels"],
                    self.val_worst_batch["preds"],
                    self.classes,
                )
                self.logger.experiment.add_figure(
                    "Images/Val_Worst_Batch", fig_worst, self.current_epoch
                )

        self.val_best_batch = {"loss": float("inf")}
        self.val_worst_batch = {"loss": -float("inf")}

    def test_step(self, batch: tuple, batch_idx: int) -> dict:
        inputs, labels = batch
        outputs = self(inputs)
        loss = self.criterion(outputs, labels)
        preds = torch.argmax(outputs, dim=1)

        self.test_acc(preds, labels)
        self.test_prec(preds, labels)
        self.test_rec(preds, labels)
        self.test_f1(preds, labels)

        self.log("test_loss", loss, on_step=False, on_epoch=True)
        self.log("test_acc", self.test_acc, on_step=False, on_epoch=True)
        self.log("test_prec", self.test_prec, on_step=False, on_epoch=True)
        self.log("test_rec", self.test_rec, on_step=False, on_epoch=True)
        self.log("test_f1", self.test_f1, on_step=False, on_epoch=True)

        return {"preds": preds, "labels": labels}

    def configure_optimizers(self) -> dict:
        lr = self.config["training"]["lr"]

        if self.model_name in ["efficientnet_b0", "efficientnet_b4"]:
            base_params = [
                p
                for n, p in self.model.named_parameters()
                if not n.startswith("classifier")
            ]
            head_params = self.model.classifier.parameters()
        elif self.model_name == "resnet18":
            base_params = [
                p for n, p in self.model.named_parameters() if not n.startswith("fc")
            ]
            head_params = self.model.fc.parameters()
        elif self.model_name == "convnext_tiny":
            base_params = [
                p
                for n, p in self.model.named_parameters()
                if not n.startswith("classifier")
            ]
            head_params = self.model.classifier.parameters()
        else:
            base_params = self.model.parameters()
            head_params = []

        optimizer = torch.optim.Adam(
            [{"params": base_params, "lr": lr * 0.1}, {"params": head_params, "lr": lr}]
        )

        scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "monitor": "val_loss"},
        }
