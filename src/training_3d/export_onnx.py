import argparse
import os
import yaml
import torch
from model import get_model
from lightning_module import BraTSLightningModule

HERE = os.path.dirname(__file__)


def export_to_onnx(ckpt_path, config_path, onnx_path, precision=16):
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    print(f"Loading checkpoint: {ckpt_path}")
    lightning_module = BraTSLightningModule.load_from_checkpoint(
        checkpoint_path=ckpt_path,
        model=get_model(config),
        config=config,
        map_location="cpu",
    )
    lightning_module.eval()
    model = lightning_module  # its forward returns only the logits, also for the VAE model

    print("Exporting to ONNX...")
    size = tuple(config['data']['spatial_size'])
    dummy_input = torch.randn(1, config['model']['in_channels'], *size)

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
    if precision == 16:  # weights and math in fp16, fp32 input/output so the backend does not change
        import onnx
        from onnxconverter_common import float16
        fp16 = float16.convert_float_to_float16(onnx.load(onnx_path), keep_io_types=True)
        onnx.save(fp16, onnx_path)
        if os.path.exists(onnx_path + ".data"):  # external weights of the fp32 export
            os.remove(onnx_path + ".data")
    print(f"Exported successfully to {onnx_path} (fp{precision})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export a 3D checkpoint to ONNX for the backend")
    parser.add_argument("--ckpt_path", required=True)
    parser.add_argument("--config_path", default=os.path.join(HERE, "config.yaml"))
    parser.add_argument("--onnx_path", default=os.path.join(HERE, "..", "..", "models", "segmentation_3d_model.onnx"))
    parser.add_argument("--precision", type=int, choices=(16, 32), default=16, help="fp16 is about 3x faster on a GPU, probabilities differ by < 0.001")
    args = parser.parse_args()
    export_to_onnx(args.ckpt_path, args.config_path, args.onnx_path, args.precision)
