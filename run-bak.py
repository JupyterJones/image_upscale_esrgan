#!/usr/bin/env python3
# run.py - Fully patched CPU-ready RealESRGAN
import os
import argparse
import torch
import numpy as np
from PIL import Image
from icecream import ic
import types, sys

# -----------------------
# Patch missing torchvision.transforms.functional_tensor
# -----------------------
try:
    from torchvision.transforms import functional_tensor
except ImportError:
    import torchvision.transforms.functional as functional_tensor
    ic("Patched missing torchvision.transforms.functional_tensor!")

# -----------------------
# Patch missing realesrgan.version
# -----------------------
try:
    import realesrgan.version
except ImportError:
    realesrgan = types.SimpleNamespace()
    realesrgan.version = types.SimpleNamespace(__version__='0.0.0')
    sys.modules['realesrgan.version'] = realesrgan.version
    ic("Patched missing realesrgan.version!")

# -----------------------
# Import RealESRGAN classes
# -----------------------
from realesrgan.archs.srvgg_arch import SRVGGNetCompact
from realesrgan.utils import RealESRGANer
ic("All imports OK!")

# -----------------------
# Arguments
# -----------------------
parser = argparse.ArgumentParser()
parser.add_argument('-n', '--model_name', type=str, default='RealESRGAN_x4plus', help='Model name')
parser.add_argument('-i', '--input', type=str, required=True, help='Input image path')
parser.add_argument('-o', '--output', type=str, required=True, help='Output image path')
parser.add_argument('--tile', type=int, default=0, help='Tile size for CPU inference')
parser.add_argument('--tile_pad', type=int, default=10, help='Tile padding')
parser.add_argument('--fp32', action='store_true', help='Use FP32 (CPU)')
args = parser.parse_args()
ic("args:", args)

device = torch.device('cpu')
ic("Using device:", device)

# -----------------------
# Model checkpoint
# -----------------------
model_path = os.path.join('weights', f"{args.model_name}.pth")
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
ic(f"Loading model checkpoint {model_path}...")

# -----------------------
# Build network manually
# -----------------------
ic(f"Building network for {args.model_name}...")
net = SRVGGNetCompact(
    num_in_ch=3,
    num_out_ch=3,
    num_feat=64,
    num_conv=16,
    upscale=4,
    act_type='prelu'
).to(device)

# -----------------------
# Load checkpoint manually
# -----------------------
checkpoint = torch.load(model_path, map_location=device)
if 'params_ema' in checkpoint:
    ic("Using EMA params from checkpoint")
    checkpoint = checkpoint['params_ema']

# Fix for FP16/CPU mismatch
for k, v in checkpoint.items():
    if v.dtype == torch.float16:
        checkpoint[k] = v.float()

net.load_state_dict(checkpoint, strict=False)
ic("Checkpoint loaded into network!")

# -----------------------
# Wrap network in RealESRGANer without internal loading
# -----------------------
model = RealESRGANer(
    scale=4,
    model_path=None,  # avoid internal load
    model=net,
    tile=args.tile,
    tile_pad=args.tile_pad,
    pre_pad=0,
    half=False,  # force FP32 for CPU
    device=device
)
ic("Model wrapped in RealESRGANer!")

# -----------------------
# Load input image
# -----------------------
ic(f"Opening input image: {args.input}")
img = Image.open(args.input).convert('RGB')
img = np.array(img)
ic("Converted input image to NumPy array:", img.shape)

# -----------------------
# Run inference
# -----------------------
ic("Running inference...")
output, _ = model.enhance(img, outscale=4)
ic("Inference done!")

# -----------------------
# Save output
# -----------------------
ic(f"Saving output to {args.output}")
output.save(args.output)
ic("Saved successfully!")
