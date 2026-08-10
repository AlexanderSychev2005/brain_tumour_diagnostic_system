import torch
import torch.nn as nn
import torchvision.models as models


class UNetEfficientNetB0(nn.Module):
    """
    Custom U-Net architecture using a pretrained EfficientNet-B0 as the encoder.
    This demonstrates the inner workings of a segmentation network.
    """

    def __init__(self, num_classes=1, pretrained=True):
        super().__init__()
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        efficientnet = models.efficientnet_b0(weights=weights)

        # --- ENCODER ---
        # EfficientNet features acts as our encoder
        self.encoder = efficientnet.features

        # Skip connection channels extracted from EfficientNet-B0
        # Layer 1: 16 channels, H/2
        # Layer 2: 24 channels, H/4
        # Layer 3: 40 channels, H/8
        # Layer 5: 112 channels, H/16
        # Layer 8 (Bottleneck): 1280 channels, H/32

        # --- DECODER ---
        # Upsample 1: 7x7 -> 14x14
        self.up1 = nn.ConvTranspose2d(1280, 256, kernel_size=2, stride=2)
        self.dec1 = self._block(256 + 112, 256)

        # Upsample 2: 14x14 -> 28x28
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = self._block(128 + 40, 128)

        # Upsample 3: 28x28 -> 56x56
        self.up3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec3 = self._block(64 + 24, 64)

        # Upsample 4: 56x56 -> 112x112
        self.up4 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec4 = self._block(32 + 16, 32)

        # Upsample 5: 112x112 -> 224x224 (No skip connection here, just upsampling)
        self.up5 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.dec5 = self._block(16, 16)

        # Final 1x1 convolution to produce the target number of classes
        self.final_conv = nn.Conv2d(16, num_classes, kernel_size=1)

    def _block(self, in_channels, out_channels):
        """Helper to create a Double Convolution block"""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        # --- ENCODER FORWARD PASS ---
        skips = []
        for i, module in enumerate(self.encoder):
            x = module(x)
            # Capture intermediate representations for skip connections
            if i in [1, 2, 3, 5]:
                skips.append(x)

        # Bottleneck (Layer 8 output)
        # skips contains: [Layer1, Layer2, Layer3, Layer5]
        s1, s2, s3, s4 = skips

        # --- DECODER FORWARD PASS ---
        # Up 1
        d = self.up1(x)  # 14x14
        d = torch.cat([d, s4], dim=1)  # Concatenate with Layer5 output
        d = self.dec1(d)

        # Up 2
        d = self.up2(d)  # 28x28
        d = torch.cat([d, s3], dim=1)  # Concatenate with Layer3 output
        d = self.dec2(d)

        # Up 3
        d = self.up3(d)  # 56x56
        d = torch.cat([d, s2], dim=1)  # Concatenate with Layer2 output
        d = self.dec3(d)

        # Up 4
        d = self.up4(d)  # 112x112
        d = torch.cat([d, s1], dim=1)  # Concatenate with Layer1 output
        d = self.dec4(d)

        # Up 5 (to original size 224x224)
        d = self.up5(d)  # 224x224
        d = self.dec5(d)

        return self.final_conv(d)


if __name__ == "__main__":
    # Test U-Net creation
    model = UNetEfficientNetB0(num_classes=1)
    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    print("UNet Output shape:", out.shape)
