# Procedural braided-river texture (aerial view): stretched, domain-warped noise heightfield with hillshading.
import numpy as np, sys
from PIL import Image, ImageFilter
rng = np.random.default_rng(int(sys.argv[4]) if len(sys.argv) > 4 else 7)
W, H, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
S = 1.8
w, h = int(W*S), int(H*S)

def layer(cx, cy):
    g = rng.standard_normal((cy, cx)).astype(np.float32)
    return np.asarray(Image.fromarray(g, "F").resize((w, h), Image.BICUBIC))

def fbm(cx, cy, oct=5, gain=.5):
    s = 0; a = 1; t = 0
    for o in range(oct):
        s = s + a*layer(cx*2**o, cy*2**o); t += a; a *= gain
    return s/t

# anisotropic: few cells along x (flow), many across y
warp = fbm(3, 3, 3)
hgt = fbm(4, 14, 5, .48)
# domain warp by shifting rows via a smooth field
ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
dx = (fbm(3, 4, 3) * w * .08); dy = (warp * h * .06)
xi = np.clip(xs + dx, 0, w-1).astype(int); yi = np.clip(ys + dy, 0, h-1).astype(int)
hgt = hgt[yi, xi]
hgt = (hgt - hgt.mean())/hgt.std()
im = Image.fromarray(hgt.astype(np.float32), "F").rotate(-28, resample=Image.BICUBIC)
ox, oy = (w-W)//2, (h-H)//2
hgt = np.asarray(im)[oy:oy+H, ox:ox+W]
fine = np.asarray(Image.fromarray(rng.standard_normal((H//6, W//6)).astype(np.float32), "F").resize((W, H), Image.BICUBIC))
hgt = hgt + .015*fine
sand = 1/(1+np.exp(-(hgt-.15)*3.2))          # bright sand bars vs dark channels
# hillshade, light from top-left
gy, gx = np.gradient(hgt*22)
nx, ny, nz = -gx, -gy, np.ones_like(gx)
n = np.sqrt(nx**2+ny**2+nz**2); L = np.array([-.5, -.6, .62]); L /= np.linalg.norm(L)
shade = np.clip((nx*L[0]+ny*L[1]+nz*L[2])/n, 0, 1)
u = np.mgrid[0:H, 0:W][1]/W; v = np.mgrid[0:H, 0:W][0]/H
edge = fbm_small = np.asarray(Image.fromarray(rng.standard_normal((3, 4)).astype(np.float32), "F").resize((W, H), Image.BICUBIC))
side = np.clip((u - .6 + .12*edge + .1*(v-.5))*5, 0, 1)[..., None]
grey_ch, grey_sd = np.array([38, 46, 47]), np.array([176, 188, 186])
gold_ch, gold_sd = np.array([26, 22, 15]), np.array([128, 98, 44])
ch = grey_ch*(1-side) + gold_ch*side; sd = grey_sd*(1-side) + gold_sd*side
img = ch + (sd-ch)*(sand[..., None]*(.35+.85*shade[..., None]))
haze = np.clip(1 - u*1.6 - v*.9, 0, 1)[..., None]**2        # pale haze top-left like the photo
img = img*(1-haze*.4) + np.array([150, 160, 160])*haze*.4
vig = (1 - .5*((u-.5)**2 + (v-.5)**2)*2)[..., None]
img = np.clip(img*vig, 0, 255).astype(np.uint8)
Image.fromarray(img).filter(ImageFilter.GaussianBlur(1.4)).save(out, quality=78, optimize=True, progressive=True)
