"""Train and test IjwiLens with the official 5 folds of ESC-50.

Fold rule: test sounds are never used in training. Test images come from the CIFAR-10 test split.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ijwilens.data import CLASSES, PAIRS, add_noise, load_esc50, load_images, log_mel, norm_images
from ijwilens.metrics import retrieval
from ijwilens.models import AudioEncoder, ImageEncoder, SharedSpace, cross_modal_loss

IMAGE_NOISE = [0.0, 0.1, 0.2, 0.3, 0.5]
AUDIO_SNR = [None, 20, 10, 0]


def train_images(x, y, epochs, batch=256):
    model = ImageEncoder(len(CLASSES))
    opt = torch.optim.AdamW(model.parameters(), 3e-3, weight_decay=5e-4)
    steps = epochs * (len(x) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-3, total_steps=steps)
    for ep in range(epochs):
        model.train()
        for idx in torch.randperm(len(x))[: len(x) // batch * batch].split(batch):
            b = norm_images(x[idx])
            if torch.rand(1) < 0.5:
                b = b.flip(3)
            dx, dy = torch.randint(-3, 4, (2,)).tolist()
            b = torch.roll(b, (dx, dy), (2, 3))
            loss = F.cross_entropy(model.head(model.features(b)), y[idx], label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        print(f"image encoder epoch {ep + 1}/{epochs} loss {loss.item():.3f}", flush=True)
    return model.eval()


def augment(m):
    """Shift in time and hide one random band of time and one of frequency."""
    m = torch.roll(m, int(torch.randint(0, m.shape[3], (1,))), 3).clone()
    f, t = int(torch.randint(0, 54, (1,))), int(torch.randint(0, m.shape[3] - 30, (1,)))
    m[:, :, f:f + 10] = 0
    m[:, :, :, t:t + 30] = 0
    return m


def train_audio(mels, target, epochs, batch=32):
    """First learn all 50 sound classes, because the six shared ones have few clips."""
    model = AudioEncoder(50)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-2)
    steps = epochs * (len(mels) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(mels))[: len(mels) // batch * batch].split(batch):
            h = model.drop(model.features(augment(mels[idx])))
            loss = F.cross_entropy(model.head(h), target[idx], label_smoothing=0.1)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return model.eval()


@torch.no_grad()
def feats(model, x, prep=lambda b: b, batch=256):
    return torch.cat([model.features(prep(b)) for b in x.split(batch)])


def train_shared(ha, ya, hi, yi, steps, per_class=16):
    space = SharedSpace(ha.shape[1], hi.shape[1])
    opt = torch.optim.AdamW(space.parameters(), 1e-3, weight_decay=1e-2)
    n = len(CLASSES)
    pool_a = [torch.where(ya == c)[0] for c in range(n)]
    pool_i = [torch.where(yi == c)[0] for c in range(n)]
    pick = lambda pool: torch.cat([p[torch.randint(len(p), (per_class,))] for p in pool])
    space.train()
    for _ in range(steps):
        a, i = pick(pool_a), pick(pool_i)
        loss = cross_modal_loss(space.embed_audio(ha[a]), space.embed_image(hi[i]), ya[a], yi[i])
        opt.zero_grad(); loss.backward(); opt.step()
    return space.eval()


@torch.no_grad()
def class_centres(space, ha, ya, hi, yi):
    """One centre per class, from training sounds and training images together."""
    za, zi = space.embed_audio(ha), space.embed_image(hi)
    c = torch.stack([za[ya == k].mean(0) + zi[yi == k].mean(0) for k in range(len(CLASSES))])
    return F.normalize(c, dim=1)


def summary(values):
    return {"mean": float(np.mean(values)), "std_over_folds": float(np.std(values)),
            "folds": [float(v) for v in values]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--image-epochs", type=int, default=12)
    ap.add_argument("--audio-epochs", type=int, default=40)
    ap.add_argument("--shared-steps", type=int, default=400)
    ap.add_argument("--images-per-sound", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/results.json")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    start = time.time()

    esc = load_esc50(args.data)
    sound_to_label = {s: i for i, s in enumerate(PAIRS.values())}
    label = torch.tensor([sound_to_label.get(c, -1) for c in esc["category"]])
    xi_tr, yi_tr, _ = load_images(args.data, "train")
    xi_te, yi_te, paths_te = load_images(args.data, "test")
    print(f"data ready in {time.time() - start:.0f}s", flush=True)

    img = train_images(xi_tr, yi_tr, args.image_epochs)
    hi_tr = feats(img, xi_tr, norm_images)
    hi_te = {}
    for s in IMAGE_NOISE:
        noisy = lambda b, s=s: norm_images((b.float() + 255 * s * torch.randn(b.shape)).clamp(0, 255))
        hi_te[s] = feats(img, xi_te, noisy)

    keep = torch.where(label >= 0)[0]
    noisy_mels = {None: esc["mels"][keep]}
    for snr in AUDIO_SNR[1:]:
        noisy_mels[snr] = torch.stack([log_mel(add_noise(esc["waves"][i], snr, rng)) for i in keep])

    names = ["sound_to_image_p10", "sound_to_image_map", "image_to_sound_map", "esc50_accuracy"]
    scores = {n: [] for n in names}
    grid = {}
    for fold in range(1, 6):
        tr = torch.from_numpy(esc["fold"] != fold)
        aud = train_audio(esc["mels"][tr], esc["target"][tr], args.audio_epochs)
        with torch.no_grad():
            logits = aud.head(feats(aud, esc["mels"][~tr]))
        scores["esc50_accuracy"].append((logits.argmax(1) == esc["target"][~tr]).float().mean().item())

        in_tr, in_te = tr[keep], ~tr[keep]
        ya_tr, ya_te = label[keep][in_tr], label[keep][in_te]
        ha_tr = feats(aud, noisy_mels[None][in_tr])
        space = train_shared(ha_tr, ya_tr, hi_tr, yi_tr, args.shared_steps)
        centres = class_centres(space, ha_tr, ya_tr, hi_tr, yi_tr)

        with torch.no_grad():
            za = {n: space.embed_audio(feats(aud, m[in_te])) for n, m in noisy_mels.items()}
            zi = {s: space.embed_image(h) for s, h in hi_te.items()}
        p10, ap_a = retrieval(za[None], zi[0.0], ya_te, yi_te)
        _, ap_i = retrieval(zi[0.0], za[None], yi_te, ya_te)
        scores["sound_to_image_p10"].append(p10.mean().item())
        scores["sound_to_image_map"].append(ap_a.mean().item())
        scores["image_to_sound_map"].append(ap_i.mean().item())

        # Join each test sound with random test images of the same class.
        a_idx, i_idx = [], []
        for j, y in enumerate(ya_te):
            pool = torch.where(yi_te == y)[0]
            i_idx.append(pool[torch.randperm(len(pool))[: args.images_per_sound]])
            a_idx.append(torch.full((args.images_per_sound,), j))
        a_idx, i_idx = torch.cat(a_idx), torch.cat(i_idx)
        y = ya_te[a_idx]
        acc = lambda s: (s.argmax(1) == y).float().mean().item()
        for snr in AUDIO_SNR:
            sa = (za[snr] @ centres.T)[a_idx]
            for s in IMAGE_NOISE:
                si = (zi[s] @ centres.T)[i_idx]
                cell = grid.setdefault(f"snr={snr},noise={s}", {"sound": [], "image": [], "both": []})
                cell["sound"].append(acc(sa)); cell["image"].append(acc(si)); cell["both"].append(acc(sa + si))
        print(f"fold {fold}: sound->image mAP {scores['sound_to_image_map'][-1]:.3f}, "
              f"image->sound mAP {scores['image_to_sound_map'][-1]:.3f}, "
              f"ESC-50 acc {scores['esc50_accuracy'][-1]:.3f} ({time.time() - start:.0f}s)", flush=True)
        if fold == 1:
            Path("checkpoints").mkdir(exist_ok=True)
            torch.save({"image": img.state_dict(), "audio": aud.state_dict(), "space": space.state_dict()},
                       "checkpoints/fold1.pt")

    result = {"classes": CLASSES, "chance": 1 / len(CLASSES), "settings": vars(args),
              "test_sounds_total": int(len(keep)), "test_images": len(yi_te),
              "scores": {k: summary(v) for k, v in scores.items()},
              "fusion": {c: {k: summary(v) for k, v in d.items()} for c, d in grid.items()}}
    Path(args.out).parent.mkdir(exist_ok=True, parents=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    print("saved", args.out)


if __name__ == "__main__":
    main()
