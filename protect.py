"""
Adversarial perturbation engine.

Applies PGD-style perturbations targeting intermediate CNN feature layers so that
the image looks unchanged to a human but confuses / poisons AI training pipelines.
Inspired by Glaze (style-protection) and Nightshade (data-poisoning) research.

NOTE: zero dependency on torchvision.transforms or torch.from_numpy — those call
torch.from_numpy() internally which raises "Numpy is not available" on Python 3.12
environments where PyTorch's numpy bridge is broken. All PIL↔tensor conversions
use PIL.tobytes() / Image.frombytes() + ctypes for fast, numpy-free memory copies.
"""

import ctypes
import io
import torch
import torch.nn as nn
import torchvision.models as models
from PIL import Image

_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32)
_STD  = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32)


def _pil_to_tensor(img: Image.Image) -> torch.Tensor:
    """PIL RGB → (1, 3, H, W) normalised float32 tensor. No numpy, no T.ToTensor()."""
    w, h = img.size
    # tobytes() returns raw H*W*3 uint8 bytes; frombuffer avoids a Python-level copy
    buf = bytearray(img.tobytes())
    t = torch.frombuffer(buf, dtype=torch.uint8).clone()   # clone: own the memory
    t = t.view(h, w, 3).float().div(255.0)                 # (H, W, 3) in [0, 1]
    t = t.permute(2, 0, 1)                                  # (3, H, W)
    mean = _MEAN.view(3, 1, 1)
    std  = _STD.view(3, 1, 1)
    return ((t - mean) / std).unsqueeze(0)                  # (1, 3, H, W)


def _tensor_to_pil(t: torch.Tensor) -> Image.Image:
    """(1,3,H,W) or (3,H,W) normalised float tensor → PIL RGB. No numpy."""
    if t.dim() == 4:
        t = t.squeeze(0)
    mean = _MEAN.view(3, 1, 1)
    std  = _STD.view(3, 1, 1)
    t = (t.cpu() * std + mean).clamp(0, 1)
    t_u8 = t.mul(255).to(torch.uint8).permute(1, 2, 0).contiguous()  # (H, W, 3)
    h, w = t_u8.shape[0], t_u8.shape[1]
    # ctypes gives us a fast C-level memcpy from the tensor's data buffer
    size = t_u8.numel()
    raw  = bytes((ctypes.c_uint8 * size).from_address(t_u8.data_ptr()))
    return Image.frombytes("RGB", (w, h), raw)


def _build_feature_extractor() -> nn.Module:
    vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT).features.to(_device).eval()
    for p in vgg.parameters():
        p.requires_grad_(False)
    return vgg


_vgg: nn.Module | None = None


def _get_vgg() -> nn.Module:
    global _vgg
    if _vgg is None:
        _vgg = _build_feature_extractor()
    return _vgg


def _extract_features(model: nn.Module, x: torch.Tensor) -> list[torch.Tensor]:
    """Return activations from VGG conv blocks relu1_2, relu2_2, relu3_3, relu4_3."""
    activations: list[torch.Tensor] = []
    target = {3, 8, 15, 22}
    hooks = []

    def make_hook(idx: int):
        def hook(_, __, out):
            if idx in target:
                activations.append(out)
        return hook

    for i, layer in enumerate(model):
        hooks.append(layer.register_forward_hook(make_hook(i)))

    model(x)
    for h in hooks:
        h.remove()

    return activations


def protect_image(
    image_bytes: bytes,
    epsilon: float = 0.06,
    steps: int = 40,
    alpha: float = 0.004,
    max_side: int = 1024,
) -> bytes:
    """
    Apply adversarial perturbations to image_bytes and return the protected PNG.

    epsilon – max perturbation magnitude on a [0, 1] pixel scale.
              Recommended range: 0.03 (subtle) – 0.10 (strong).
    """
    model = _get_vgg()

    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    original_size = img.size
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.LANCZOS)

    x_orig = _pil_to_tensor(img).to(_device)   # (1, 3, H, W)

    with torch.no_grad():
        feats_orig = _extract_features(model, x_orig)

    # Valid pixel range in normalised space — lets us clamp without any PIL roundtrip
    lo = (( 0.0 - _MEAN) / _STD).view(1, 3, 1, 1).to(_device)
    hi = (( 1.0 - _MEAN) / _STD).view(1, 3, 1, 1).to(_device)

    delta = torch.empty_like(x_orig).uniform_(-epsilon, epsilon)
    delta.requires_grad_(True)

    for _ in range(steps):
        feats_adv = _extract_features(model, x_orig + delta)

        loss = sum(
            -torch.mean((fa - fo.detach()) ** 2)
            for fa, fo in zip(feats_adv, feats_orig)
        )
        loss.backward()

        with torch.no_grad():
            delta.data -= alpha * delta.grad.sign()
            delta.data  = delta.data.clamp(-epsilon, epsilon)
            delta.data  = (x_orig + delta.data).clamp(lo, hi) - x_orig

        delta.grad.zero_()

    with torch.no_grad():
        out = _tensor_to_pil((x_orig + delta).squeeze(0).cpu())

    if out.size != original_size:
        out = out.resize(original_size, Image.LANCZOS)

    buf = io.BytesIO()
    out.save(buf, format="PNG", optimize=False)
    return buf.getvalue()
