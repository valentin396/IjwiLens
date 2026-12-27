"""Pick a test sound and show the 8 CIFAR-10 test images that the model puts closest to it.

Needs checkpoints/fold1.pt from train.py. Sounds of fold 1 were not used to train that model.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from ijwilens.data import PAIRS, load_esc50, load_images, norm_images
from ijwilens.models import AudioEncoder, ImageEncoder, SharedSpace

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--sound", default="dog", choices=list(PAIRS.values()))
ap.add_argument("--out", default="results/demo.png")
a = ap.parse_args()

ck = torch.load("checkpoints/fold1.pt")
img, aud = ImageEncoder(6), AudioEncoder(50)
img.load_state_dict(ck["image"]); aud.load_state_dict(ck["audio"])
space = SharedSpace(aud.dim, img.dim); space.load_state_dict(ck["space"])
img.eval(); aud.eval(); space.eval()

esc = load_esc50(a.data)
x, y, _ = load_images(a.data, "test")
i = next(k for k in range(len(esc["files"])) if esc["fold"][k] == 1 and esc["category"][k] == a.sound)
with torch.no_grad():
    za = space.embed_audio(aud.features(esc["mels"][i:i + 1]))
    zi = torch.cat([space.embed_image(img.features(norm_images(b))) for b in x.split(256)])
top = (za @ zi.T)[0].topk(8).indices
names = list(PAIRS)
fig, ax = plt.subplots(1, 8, figsize=(12, 2))
for k, j in enumerate(top):
    ax[k].imshow(x[j].permute(1, 2, 0)); ax[k].axis("off"); ax[k].set_title(names[y[j]], fontsize=8)
fig.suptitle(f"Closest images to the sound '{a.sound}' ({esc['files'][i]})")
fig.savefig(a.out, dpi=130, bbox_inches="tight")
print("saved", a.out)
