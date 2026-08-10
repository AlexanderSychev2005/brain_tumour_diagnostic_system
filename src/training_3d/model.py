import torch.nn as nn
from monai.networks.nets import SegResNet, UNet

def get_model(config):
    """
    Returns a 3D Segmentation model based on the configuration.
    SegResNet is the default state-of-the-art for BraTS 3D Segmentation in MONAI.
    """
    # Using SegResNet as it has built-in optimizations for 3D MRI.
    # Alternatively, you could use UNet:
    # model = UNet(
    #     spatial_dims=3,
    #     in_channels=config['model']['in_channels'],
    #     out_channels=config['model']['out_channels'],
    #     channels=config['model']['channels'],
    #     strides=config['model']['strides'],
    #     num_res_units=config['model']['num_res_units'],
    # )
    
    model = SegResNet(
        spatial_dims=3,
        init_filters=16,
        in_channels=config['model']['in_channels'],   # 4
        out_channels=config['model']['out_channels'], # 3 (TC, WT, ET)
        dropout_prob=0.2,
    )
    return model
