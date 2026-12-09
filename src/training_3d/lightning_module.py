import torch
import pytorch_lightning as pl
from monai.losses import DiceLoss
from monai.metrics import DiceMetric
from monai.inferers import sliding_window_inference
from monai.transforms import AsDiscrete

class BraTSLightningModule(pl.LightningModule):
    def __init__(self, model, config):
        super().__init__()
        self.model = model
        self.config = config
        
        # Squared-denominator Dice (as in the paper) plus BCE. The old Dice had smooth_nr=0, so a channel with an
        # empty target (ET is often absent in pediatric tumours) got no gradient and false ET was never penalised.
        self.dice_loss = DiceLoss(smooth_nr=1e-5, smooth_dr=1e-5, squared_pred=True, to_onehot_y=False, sigmoid=True)
        self.bce_loss = torch.nn.BCEWithLogitsLoss()
        self.use_vae = config['model'].get('use_vae', False)
        self.vae_weight = config['model'].get('vae_weight', 0.1)  # 0.1 in the paper

        # Metric
        # mean_batch keeps one Dice per channel (TC, WT, ET)
        self.dice_metric = DiceMetric(include_background=True, reduction="mean_batch", get_not_nans=False)
        
        # Post processing
        self.post_pred = AsDiscrete(threshold=0.5)

    def loss_function(self, outputs, labels):
        return self.dice_loss(outputs, labels) + self.bce_loss(outputs, labels)

    def forward(self, x):
        out = self.model(x)
        # SegResNetVAE returns (logits, vae_loss) and the loss is None in eval mode
        return out[0] if isinstance(out, tuple) else out

    def configure_optimizers(self):
        # Adam with L2 1e-5 and polynomial decay (1 - epoch / epochs) ** 0.9, as in the paper
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.config['training']['learning_rate'],
            weight_decay=self.config['training']['weight_decay']
        )
        scheduler = torch.optim.lr_scheduler.PolynomialLR(
            optimizer, total_iters=self.config['training']['max_epochs'], power=0.9)
        return {"optimizer": optimizer, "lr_scheduler": scheduler}

    def training_step(self, batch, batch_idx):
        images, labels = batch["image"], batch["label"]
        if self.use_vae:
            outputs, vae_loss = self.model(images)
            loss = self.loss_function(outputs, labels) + self.vae_weight * vae_loss
            self.log("train_vae_loss", vae_loss, on_step=False, on_epoch=True)
        else:
            loss = self.loss_function(self.forward(images), labels)

        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        images, labels = batch["image"], batch["label"]
        
        # In 3D, validation is often done using sliding window inference
        # because the whole volume might not fit in memory at original size.
        # For simplicity, if we pad/crop to spatial_size, we can just forward pass,
        # but sliding_window is standard practice.
        roi_size = tuple(self.config['data']['spatial_size'])
        sw_batch_size = 4
        outputs = sliding_window_inference(images, roi_size, sw_batch_size, self.forward)
        
        loss = self.loss_function(outputs, labels)
        
        # Calculate Dice metric
        val_outputs = [self.post_pred(i) for i in outputs]
        self.dice_metric(y_pred=val_outputs, y=labels)
        
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def _log_dice(self, prefix):
        dice = self.dice_metric.aggregate()
        self.dice_metric.reset()
        for name, value in zip(("tc", "wt", "et"), dice):
            self.log(f"{prefix}_dice_{name}", value)
        self.log(f"{prefix}_mean_dice", dice.mean(), prog_bar=True)

    def on_validation_epoch_end(self):
        self._log_dice("val")

    def test_step(self, batch, batch_idx):
        images, labels = batch["image"], batch["label"]
        
        roi_size = tuple(self.config['data']['spatial_size'])
        sw_batch_size = 4
        outputs = sliding_window_inference(images, roi_size, sw_batch_size, self.forward)
        
        loss = self.loss_function(outputs, labels)
        
        val_outputs = [self.post_pred(i) for i in outputs]
        self.dice_metric(y_pred=val_outputs, y=labels)
        
        self.log("test_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def on_test_epoch_end(self):
        self._log_dice("test")
