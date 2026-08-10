import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import torchvision
from segmentation.model import UNetEfficientNetB0


class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1.0) -> None:
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # inputs are logits, so apply sigmoid
        inputs = torch.sigmoid(inputs)

        # Flatten label and prediction tensors
        inputs = inputs.view(-1)
        targets = targets.view(-1)

        intersection = (inputs * targets).sum()
        dice = (2.0 * intersection + self.smooth) / (
            inputs.sum() + targets.sum() + self.smooth
        )

        return 1 - dice


class SegmentationLightningModule(pl.LightningModule):
    def __init__(self, learning_rate: float = 1e-3) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.model = UNetEfficientNetB0(num_classes=1)
        # Use a combination of BCE and Dice Loss for robust segmentation
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()

        self._reset_batch_trackers()

    def _reset_batch_trackers(self) -> None:
        self.val_best_loss = float("inf")
        self.val_worst_loss = -float("inf")
        self.val_best_batch = None
        self.val_worst_batch = None

        self.train_best_loss = float("inf")
        self.train_worst_loss = -float("inf")
        self.train_best_batch = None
        self.train_worst_batch = None

    def on_train_epoch_start(self) -> None:
        self._reset_batch_trackers()

    def on_validation_epoch_start(self) -> None:
        self.val_best_loss = float("inf")
        self.val_worst_loss = -float("inf")
        self.val_best_batch = None
        self.val_worst_batch = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def _shared_step(self, batch: tuple, batch_idx: int, prefix: str) -> tuple:
        x, y = batch
        logits = self(x)

        bce_loss = self.bce(logits, y)
        dice_loss = self.dice(logits, y)
        loss = bce_loss + dice_loss

        # Calculate IoU (Intersection over Union)
        preds = (torch.sigmoid(logits) > 0.5).float()
        intersection = (preds * y).sum()
        union = preds.sum() + y.sum() - intersection
        iou = (intersection + 1e-6) / (union + 1e-6)

        self.log(f"{prefix}_loss", loss, prog_bar=True, sync_dist=True)
        self.log(f"{prefix}_bce", bce_loss, sync_dist=True)
        self.log(f"{prefix}_dice", dice_loss, sync_dist=True)
        self.log(f"{prefix}_iou", iou, prog_bar=True, sync_dist=True)

        return loss, x, y, logits

    def training_step(self, batch: tuple, batch_idx: int) -> torch.Tensor:
        loss, x, y, logits = self._shared_step(batch, batch_idx, "train")

        if loss < self.train_best_loss:
            self.train_best_loss = loss.detach()
            self.train_best_batch = (x.detach(), y.detach(), logits.detach())
        if loss > self.train_worst_loss:
            self.train_worst_loss = loss.detach()
            self.train_worst_batch = (x.detach(), y.detach(), logits.detach())

        return loss

    def validation_step(self, batch: tuple, batch_idx: int) -> torch.Tensor:
        loss, x, y, logits = self._shared_step(batch, batch_idx, "val")

        if loss < self.val_best_loss:
            self.val_best_loss = loss.detach()
            self.val_best_batch = (x.detach(), y.detach(), logits.detach())
        if loss > self.val_worst_loss:
            self.val_worst_loss = loss.detach()
            self.val_worst_batch = (x.detach(), y.detach(), logits.detach())

        return loss

    def test_step(self, batch: tuple, batch_idx: int) -> torch.Tensor:
        loss, x, y, logits = self._shared_step(batch, batch_idx, "test")
        return loss

    def _create_image_grid(
        self,
        images: torch.Tensor,
        masks: torch.Tensor,
        logits: torch.Tensor,
        max_images: int = 4,
    ) -> torch.Tensor:
        # images: [B, 3, H, W], masks: [B, 1, H, W], logits: [B, 1, H, W]
        B = min(images.size(0), max_images)
        preds = (torch.sigmoid(logits[:B]) > 0.5).float()
        masks = masks[:B]
        imgs = images[:B].clone()

        # Unnormalize images
        mean = torch.tensor([0.485, 0.456, 0.406], device=imgs.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=imgs.device).view(1, 3, 1, 1)
        imgs = imgs * std + mean
        imgs = imgs.clamp(0, 1)

        # Convert masks and preds to 3 channels to concatenate
        masks_3c = masks.repeat(1, 3, 1, 1)
        preds_3c = preds.repeat(1, 3, 1, 1)

        # [B, 3, H, W*3] - Image | Ground Truth | Prediction
        combined = torch.cat([imgs, masks_3c, preds_3c], dim=3)
        grid = torchvision.utils.make_grid(combined, nrow=1, padding=5, pad_value=1.0)
        return grid

    def on_train_epoch_end(self) -> None:
        if self.train_best_batch is not None and self.logger is not None:
            grid_best = self._create_image_grid(*self.train_best_batch)
            self.logger.experiment.add_image(
                "train/best_batch (Orig | GT | Pred)", grid_best, self.current_epoch
            )
        if self.train_worst_batch is not None and self.logger is not None:
            grid_worst = self._create_image_grid(*self.train_worst_batch)
            self.logger.experiment.add_image(
                "train/worst_batch (Orig | GT | Pred)", grid_worst, self.current_epoch
            )

    def on_validation_epoch_end(self) -> None:
        if self.val_best_batch is not None and self.logger is not None:
            grid_best = self._create_image_grid(*self.val_best_batch)
            self.logger.experiment.add_image(
                "val/best_batch (Orig | GT | Pred)", grid_best, self.current_epoch
            )
        if self.val_worst_batch is not None and self.logger is not None:
            grid_worst = self._create_image_grid(*self.val_worst_batch)
            self.logger.experiment.add_image(
                "val/worst_batch (Orig | GT | Pred)", grid_worst, self.current_epoch
            )

    def configure_optimizers(self) -> dict:
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.learning_rate)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=2
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss",
            },
        }
