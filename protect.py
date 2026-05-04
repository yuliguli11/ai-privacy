"""
Adversarial perturbation engine.

Applies PGD-style perturbations targeting intermediate CNN feature layers so that
the image looks unchanged to a human but confuses / poisons AI training pipelines.
Inspired by Glaze (style-protection) and Nightshade (data-poisoning) research.
"""

import io
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image

# ---------------------------------------------------------------------------
# Feature extractor – we hook into multiple VGG16 layers so the perturbation
# disrupts low-level texture features (used heavily in style-transfer / CLIP).
# ---------------------------------------------------------------------------

_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_MEAN = [0.485, 0.456, 0.406]
_STD  = [0.229, 0.224, 0.225]

_to_tensor = T.Compose([
    T.ToTensor(),
    T.Normalize(mean=_MEAN, std=_STD),
])

_from_tensor = T.Compose([
    T.Normalize(mean=[-m/s for m, s in zip(_MEAN, _STD)],
                std=[1/s for s in _STD]),
])


def _build_feature_extractor():
    vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT).features.to(_device).eval()
    # Freeze all params – we only update the input image.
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
    """Return activations from several VGG conv blocks."""
    hooks, activations = [], []

    target_indices = {3, 8, 15, 22}   # relu1_2, relu2_2, relu3_3, relu4_3

    def make_hook(idx):
        def hook(_, __, output):
            if idx in target_indices:
                activations.append(output)
        return hook

    for i, layer in enumerate(model):
        hooks.append(layer.register_forward_hook(make_hook(i)))

    model(x)
    for h in hooks:
        h.remove()

    return activations


# ---------------------------------------------------------------------------
# PGD perturbation
# ---------------------------------------------------------------------------

def protect_image(
    image_bytes: bytes,
    epsilon: float = 0.06,      # max perturbation magnitude (0-1 scale)
    steps: int = 40,
    alpha: float = 0.004,       # step size
    max_side: int = 1024,
) -> bytes:
    """
    Apply adversarial perturbations to *image_bytes* and return
    the protected image as PNG bytes.

    epsilon  – controls how strong the perturbation is.
               Higher = more protection, slightly more visible noise.
               Recommended range: 0.03 (subtle) – 0.10 (strong).
    """
    model = _get_vgg()

    # --- load & optionally downscale (keep aspect ratio) ---
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    original_size = img.size
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.LANCZOS)

    x_orig = _to_tensor(img).unsqueeze(0).to(_device)      # (1,3,H,W)

    # Target: random noise in feature space – drives features away from the
    # original representation so any model trained on this image learns garbage.
    with torch.no_grad():
        feats_orig = _extract_features(model, x_orig)

    # Valid pixel range expressed in normalised space (avoids any PIL/numpy roundtrip
    # inside the loop, which is what caused "Numpy is not available" on some setups).
    lo = torch.tensor([(0 - m) / s for m, s in zip(_MEAN, _STD)],
                      device=_device).view(1, 3, 1, 1)
    hi = torch.tensor([(1 - m) / s for m, s in zip(_MEAN, _STD)],
                      device=_device).view(1, 3, 1, 1)

    # Start from a slightly noisy copy
    delta = torch.empty_like(x_orig).uniform_(-epsilon, epsilon)
    delta.requires_grad_(True)

    for _ in range(steps):
        x_adv = x_orig + delta
        feats_adv = _extract_features(model, x_adv)

        # Maximise L2 distance in feature space (untargeted style disruption)
        loss = sum(
            -torch.mean((fa - fo.detach()) ** 2)
            for fa, fo in zip(feats_adv, feats_orig)
        )

        loss.backward()

        with torch.no_grad():
            delta.data = delta.data - alpha * delta.grad.sign()
            delta.data = delta.data.clamp(-epsilon, epsilon)
            # Clamp so x_orig + delta stays within valid normalised pixel range
            delta.data = (x_orig + delta.data).clamp(lo, hi) - x_orig

        delta.grad.zero_()

    # --- reconstruct final image (pure numpy, no torchvision ToPILImage) ---
    with torch.no_grad():
        x_out = (x_orig + delta).squeeze(0).cpu()          # (3, H, W) normalised
        # Denormalise to [0, 1]
        mean_t = torch.tensor(_MEAN).view(3, 1, 1)
        std_t  = torch.tensor(_STD).view(3, 1, 1)
        x_01 = (x_out * std_t + mean_t).clamp(0, 1)
        # (3, H, W) float → (H, W, 3) uint8 → PIL
        arr = (x_01.permute(1, 2, 0).numpy() * 255).astype(np.uint8)

    out_img = Image.fromarray(arr, mode="RGB")

    # Resize back to original dimensions if we downscaled
    if out_img.size != original_size:
        out_img = out_img.resize(original_size, Image.LANCZOS)

    buf = io.BytesIO()
    out_img.save(buf, format="PNG", optimize=False)
    return buf.getvalue()
