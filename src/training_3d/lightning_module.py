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
        
        # We use DiceLoss with sigmoid for multi-label classification.
        # BraTS outputs are highly imbalanced, so Dice Loss is essential.
        self.loss_function = DiceLoss(smooth_nr=0, smooth_dr=1e-5, squared_pred=True, to_onehot_y=False, sigmoid=True)
        
        # Metric
        self.dice_metric = DiceMetric(include_background=True, reduction="mean", get_not_nans=False)
        
        # Post processing
        self.post_pred = AsDiscrete(threshold=0.5)

    def forward(self, x):
        return self.model(x)

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(
            self.model.parameters(), 
            lr=self.config['training']['learning_rate'], 
            weight_decay=self.config['training']['weight_decay']
        )
        # Cosine Annealing is popular for BraTS
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.config['training']['max_epochs'])
        return {"optimizer": optimizer, "lr_scheduler": scheduler}

    def training_step(self, batch, batch_idx):
        images, labels = batch["image"], batch["label"]
        outputs = self.forward(images)
        loss = self.loss_function(outputs, labels)
        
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

    def on_validation_epoch_end(self):
        metric = self.dice_metric.aggregate().item()
        self.dice_metric.reset()
        self.log("val_mean_dice", metric, prog_bar=True)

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
        metric = self.dice_metric.aggregate().item()
        self.dice_metric.reset()
        self.log("test_mean_dice", metric, prog_bar=True)
