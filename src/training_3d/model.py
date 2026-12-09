from monai.networks.nets import SegResNet, SegResNetVAE


def get_model(config):
    """
    SegResNet is the architecture of Myronenko (BraTS 2018 winner, arXiv 1810.11654).
    With model.use_vae the autoencoder branch of that paper is added: it reconstructs the input from the
    encoder output and regularizes the encoder during training only. At inference both models are identical.
    """
    m = config['model']
    kwargs = dict(
        spatial_dims=3,
        init_filters=m.get('init_filters', 16),  # 32 in the paper
        in_channels=m['in_channels'],            # 4
        out_channels=m['out_channels'],          # 3 (TC, WT, ET)
        dropout_prob=0.2,
    )
    if m.get('use_vae', False):
        # vae_nz=256: 128 means + 128 standard deviations, as in the paper.
        # input_image_size must equal the training patch; it is divisible by 16 for the dense layers.
        return SegResNetVAE(input_image_size=tuple(config['data']['spatial_size']),
                            vae_estimate_std=True, vae_nz=256, **kwargs)
    return SegResNet(**kwargs)
