#!/mnt/HDD500/realesrgan-cpu/bin/python
import os
import argparse
import torch
import numpy as np
from PIL import Image
from icecream import ic
import types, sys

# Patch missing modules
try:
    from torchvision.transforms import functional_tensor
except ImportError:
    import torchvision.transforms.functional as functional_tensor
    ic("Patched missing torchvision.transforms.functional_tensor!")

# Patch missing version
try:
    import realesrgan.version
except ImportError:
    realesrgan = types.SimpleNamespace()
    realesrgan.version = types.SimpleNamespace(__version__='0.0.0')
    sys.modules['realesrgan.version'] = realesrgan.version
    ic("Patched missing realesrgan.version!")

from realesrgan.archs.srvgg_arch import SRVGGNetCompact
from realesrgan.utils import RealESRGANer as _RealESRGANer
ic("All imports OK!")

# Arguments
parser = argparse.ArgumentParser()
parser.add_argument('-n', '--model_name', type=str, default='RealESRGAN_x4plus')
parser.add_argument('-i', '--input', type=str, required=True)
parser.add_argument('-o', '--output', type=str, required=True)
parser.add_argument('--tile', type=int, default=0)
parser.add_argument('--tile_pad', type=int, default=10)
parser.add_argument('--fp32', action='store_true')
args = parser.parse_args()
ic("args:", args)

device = torch.device('cpu')
ic("Using device:", device)

# Load checkpoint manually
model_path = os.path.join('weights', f"{args.model_name}.pth")
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
ic(f"Loading model checkpoint {model_path}...")

net = SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=16, upscale=4, act_type='prelu').to(device)
checkpoint = torch.load(model_path, map_location=device)
if 'params_ema' in checkpoint:
    ic("Using EMA params from checkpoint")
    checkpoint = checkpoint['params_ema']

# Convert FP16 → FP32 for CPU
for k, v in checkpoint.items():
    if v.dtype == torch.float16:
        checkpoint[k] = v.float()

net.load_state_dict(checkpoint, strict=False)
ic("Checkpoint loaded into network!")

# Fully patched RealESRGANer
class RealESRGANer(_RealESRGANer):
    def __init__(self, model, scale=4, tile=0, tile_pad=10, pre_pad=0, half=False, device=None):
        self.model = model
        self.scale = scale
        self.tile_size = tile
        self.tile_pad = tile_pad
        self.pre_pad = pre_pad
        self.half = half
        self.device = device
        self.mod_scale = None           # patch missing attribute
        self.img = None                 # placeholder for enhance()
        self.output = None
        self.model.eval()
        ic("Patched RealESRGANer with all required attributes!")

    # Patch methods that use model_path internally
    def enhance(self, img, outscale=None, alpha_upsampler='realesrgan', only_center=False):
        self.img = img
        return super().enhance(img, outscale=outscale)

# Wrap network
model = RealESRGANer(model=net, tile=args.tile, tile_pad=args.tile_pad, device=device)

# Load input image
img = Image.open(args.input).convert('RGB')
img = np.array(img)
ic("Input image shape:", img.shape)

# Run inference
output, _ = model.enhance(img, outscale=4)
ic("Inference done!")

# Save output
Image.fromarray(output).save(args.output)
ic(f"Saved to {args.output}")
