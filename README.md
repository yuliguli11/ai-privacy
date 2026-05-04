# AI Shield – Image Protection Tool

Upload a photo and apply adversarial perturbations that protect it from being used to train or replicate AI models. Inspired by [Nightshade](https://nightshade.cs.uchicago.edu/) and [Glaze](https://glaze.cs.uchicago.edu/) research.

## How it works

The tool runs a PGD (Projected Gradient Descent) adversarial attack against the intermediate feature layers of a pre-trained VGG16 network. The resulting perturbations are:

- **Visually imperceptible** – kept below a small epsilon budget (~0.03–0.10 on a 0–1 scale).
- **Feature-space disruptive** – maximise the distance from the original's CNN feature representation, so models trained on the image learn corrupted features.
- **Broad-spectrum** – targets four VGG conv blocks (relu1_2, relu2_2, relu3_3, relu4_3), the layers most commonly used in style transfer, CLIP embedding, and diffusion model training.

## Quick start

```bash
pip install -r requirements.txt
python app.py
# → open http://localhost:5000
```

### Production (gunicorn)

```bash
gunicorn -w 2 -b 0.0.0.0:5000 app:app
```

> **Note:** The first request downloads a ~550 MB VGG16 checkpoint from torchvision's model hub. Subsequent requests reuse the cached model. GPU is used automatically when available.

## Protection strengths

| Level    | Epsilon | Steps | Notes |
|----------|---------|-------|-------|
| Subtle   | 0.03    | 30    | Least visible, lighter disruption |
| Balanced | 0.06    | 40    | Recommended default |
| Strong   | 0.10    | 50    | Maximum protection, faint noise visible on large smooth gradients |

## Limitations

- Determined adversaries with access to many models may partially overcome single-model perturbations.
- JPEG re-compression can reduce perturbation effectiveness — always share as PNG when possible.
- This is a research-grade tool, not a certified guarantee.
