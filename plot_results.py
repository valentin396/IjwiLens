"""Draw the fusion heatmaps from results/results.json."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

r = json.load(open("results/results.json"))
snrs, noises = ["None", "20", "10", "0"], ["0.0", "0.1", "0.2", "0.3", "0.5"]
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
for ax, key, title in zip(axes, ["sound", "image", "both"], ["Sound only", "Image only", "Sound + image"]):
    m = np.array([[r["fusion"][f"snr={s},noise={n}"][key]["mean"] for n in noises] for s in snrs])
    im = ax.imshow(m, vmin=0.2, vmax=1, cmap="viridis")
    ax.set_xticks(range(5), noises); ax.set_yticks(range(4), ["clean", "20 dB", "10 dB", "0 dB"])
    ax.set_xlabel("image noise level"); ax.set_title(title)
    for i in range(4):
        for j in range(5):
            ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", color="w" if m[i, j] < 0.7 else "k", fontsize=8)
axes[0].set_ylabel("sound noise (SNR)")
fig.colorbar(im, ax=axes, label="accuracy (6 classes, chance 0.17)")
fig.savefig("results/fusion_heatmaps.png", dpi=130, bbox_inches="tight")
