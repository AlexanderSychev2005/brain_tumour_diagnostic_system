import os
import yaml
import torch
from model import get_model
from lightning_module import BraTSLightningModule

def export_to_onnx():
    config_path = "src/config.yaml"
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # Use the best checkpoint we found
    ckpt_path = "3D_Segmentation_checkpoints_new/brats-3d-epoch=84-val_mean_dice=0.6639.ckpt"
    
    print(f"Loading checkpoint: {ckpt_path}")
    base_model = get_model(config)
    lightning_module = BraTSLightningModule.load_from_checkpoint(
        checkpoint_path=ckpt_path,
        model=base_model,
        config=config
    )
    
    lightning_module.eval()
    model = lightning_module.model
    
    print("Exporting to ONNX...")
    # Create dummy input with the expected spatial size for sliding window
    device = next(model.parameters()).device
    dummy_input = torch.randn(1, 4, 96, 96, 96, device=device)
    
    onnx_path = "model.onnx"
    torch.onnx.export(
        model, 
        dummy_input, 
        onnx_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size', 2: 'depth', 3: 'height', 4: 'width'},
            'output': {0: 'batch_size', 2: 'depth', 3: 'height', 4: 'width'}
        }
    )
    print(f"Exported successfully to {onnx_path}")

if __name__ == "__main__":
    export_to_onnx()
