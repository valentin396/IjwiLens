# IjwiLens

Find the pictures that match a sound, and the sounds that match a picture.

*Ijwi* means "voice" or "sound" in Kinyarwanda.

A sound clip and an image go into two small neural networks. Each network turns its input into a list of 128 numbers. Training pushes a dog bark and a dog photo close together in this shared space. After that, you can search images with a sound, or sounds with an image, and you can combine both senses to make a decision.

![Closest images to a dog sound](results/demo.png)

*A dog sound the model never saw in training, and the 8 test images it puts closest. All 8 are dogs.*

## What I tested

1. **Cross-modal search.** Given a sound, rank 6000 test images. Given an image, rank test sounds.
2. **Fusion under noise.** Add noise to the sound, the image, or both. Does using both senses beat using one?

## Data

| | Source | Use |
|---|---|---|
| Sounds | [ESC-50](https://github.com/karolpiczak/ESC-50): 2000 clips of 5 seconds, 50 classes | 6 classes are matched to images. The other 44 are used only to pre-train the sound network. |
| Images | CIFAR-10 (32x32 photos) | 6 classes that match a sound |

The six pairs: airplane, car (matched with car horn), bird (matched with chirping birds), cat, dog, frog.

Sounds and images are paired **by class**, not by recording. No real clip has a matching photo. This is a simplification.

## Results

Test sounds are never used in training. I used the 5 official folds of ESC-50, so there are 5 runs, each with a new model. Test images come from the CIFAR-10 test split. All numbers are the mean over 5 folds. One random seed was used.

| Measure | Result | Chance |
|---|---|---|
| Sound to image search, mean average precision | 0.82 (+/- 0.02) | about 0.17 |
| Image to sound search, mean average precision | 0.86 (+/- 0.02) | about 0.17 |
| Sound to image, precision of the top 10 | 0.85 | 0.17 |
| Sound network alone, accuracy on all 50 ESC-50 classes | 0.82 (+/- 0.03) | 0.02 |

(+/- is the spread between the 5 folds.)

### Fusion under noise

To decide a class, I add the similarity of the sound and the similarity of the image to each class centre, with equal weight. Accuracy over 6 classes:

![Fusion heatmaps](results/fusion_heatmaps.png)

- **Clean inputs:** sound alone 0.93, image alone 0.85, both 0.98.
- **When one sense is damaged, the other helps.** Clean sound with very noisy images: image alone falls to 0.18, but both together keep 0.90. Clean images with very noisy sound (0 dB): sound alone 0.38, both 0.85.
- **When both are damaged, equal-weight fusion does not help.** At 10 dB sound noise and image noise 0.3, sound alone gets 0.60 but both together get only 0.45. The model does not know which sense to trust. A weight based on how confident each sense is would likely fix this. I have not tried it.

## Limits

- CIFAR-10 images are tiny (32x32), and there are only 6 classes. Real recordings and photos are much harder.
- Pairing by class means the model learns "same label", not "same event".
- One seed. The differences between small settings are not tested.
- The noise is white noise on the sound and Gaussian noise on pixels. Real noise is different.

## How to run

```bash
pip install -r requirements.txt
./download_data.sh          # about 700 MB
python train.py             # about 40 minutes on 2 CPU cores, no GPU needed
python plot_results.py
python demo.py --sound dog  # also: airplane, car_horn, chirping_birds, cat, frog
pytest                      # 6 unit tests
```

Files:

- `ijwilens/data.py`: loading, log-mel features, noise
- `ijwilens/models.py`: the two networks, the shared space, the loss
- `ijwilens/metrics.py`: search scores
- `train.py`: the full experiment
- `results/results.json`: all numbers, including every fold

## Method in short

1. The image network is trained to classify the 6 classes.
2. The sound network is trained on the 50-class task of the training folds, with time shift and random masking.
3. Two small projection layers are trained with a contrastive loss. Sounds and images of the same class are pulled together, and others are pushed apart.

## License

Code: MIT. ESC-50 is licensed CC BY-NC, so use it for non-commercial work only.
