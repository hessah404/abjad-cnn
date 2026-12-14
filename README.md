# Abjad (أبجد)

**Recognizing children's handwritten Arabic letters with a convolutional neural network.**

<p align="center">
  <img width="1280" height="719" alt="image" src="https://github.com/user-attachments/assets/3b8f30b6-2736-4d57-a920-58a546707398" />
 <img width="1280" height="720" alt="image" src="https://github.com/user-attachments/assets/96115b08-13d5-4ff1-bd08-96e261533ddb" />
</p>

Abjad is our project for CSC462 (Machine Learning) at King Saud University. We train a convolutional neural network to classify handwritten Arabic letters and study how data augmentation affects its learning curve.

The model is trained on [Hijja](https://github.com/israksu/Hijja2), a public dataset of 47,434 letters written by 591 school children aged 7–12 in Riyadh. It covers 29 classes: the 28 letters plus hamza.

## What this project looks at

1. **Does augmentation help, and when?** A learning-curve study compares training with and without random rotation, translation and zoom, from 1,660 to 33,204 training letters.
2. **Where does it fail?** A per-letter analysis shows which letters the model struggles with.

## Approach

| Part | Choice |
|---|---|
| Input | 32×32 grayscale, white ink on black, ink scaled to fit 25 px and centered |
| Augmentation (training only) | Random rotation, translation and zoom, applied inside the model and switched off at inference |
| Network | 3 blocks of 2 × (3×3 conv, BatchNorm, ReLU), max pooling and spatial dropout, with 32 / 64 / 96 filters |
| Head | Flatten (keeps dot and stroke positions), Dense 64, dropout 0.35, softmax over 29 classes |
| Size | 304,829 parameters |
| Training | Adam (5e-4), batch size 64, up to 65 epochs, learning-rate halving on plateau, early stopping, best-validation-loss weights restored |
| Split | Official Hijja training CSV (37,933 letters), stratified 33,204 train / 4,729 validation, seed 42 |

The feature map is flattened instead of globally averaged; in Arabic, letters can differ only by the position or number of dots, and global pooling would throw that position away.

The notebook compares two augmentation recipes:

| Recipe | Rotation | Translation | Zoom |
|---|---|---|---|
| `aug_moderate` | ±8° | ±2 px | ±8% |
| `aug_strong` | ±12° | ±3 px | ±12% |

![Original Hijja letters (top) and the same letters after the demo-style preprocessing (bottom)](figures/preprocessing_preview.png)

## Results

Models were selected using validation data only (seed 42). The official test split was opened once, at the end, for the final result below.

### Choosing a recipe

| Recipe | Validation accuracy | Macro recall | Epochs | Training time (GPU) |
|---|---|---|---|---|
| `aug_strong` | **91.80%** | 90.99% | 65 | 14.5 min |
| `aug_moderate` | 91.54% | 90.72% | 53 | 12.7 min |

`aug_strong` is the selected model. The 0.25-point gap is about 12 letters out of 4,729 on a single run, so the two recipes are effectively tied.

### Final result on the test split

The selected model, `aug_strong`, was evaluated once on the official Hijja test split.

<paste the table printed by Section 8 here>

Validation accuracy is slightly optimistic because the same validation set was used to choose the recipe; the test result is the unbiased estimate. The ± value is a 95% interval that reflects only the size of the test set.

### Augmentation matters most when data is scarce

![Learning curve: validation and training error against training-set size, with and without augmentation](figures/learning_curve.png)

| Training letters | Validation error, no augmentation | Validation error, with augmentation | Gain |
|---|---|---|---|
| 1,660 | 40.73% | 27.32% | 13.4 points |
| 3,320 | 22.50% | 16.47% | 6.0 points |
| 8,301 | 13.26% | 11.97% | 1.3 points |
| 16,602 | 10.70% | 9.90% | 0.8 points |
| 33,204 | 9.35% | 8.20% | 1.2 points |

With few examples, the un-augmented model memorizes the training set (0.3% training error at 3,320 letters against 22.5% validation error), and augmentation narrows that gap sharply. With the full training set the benefit shrinks to about one point. Both curves are still sloping down at the full size, so more data would likely help. This is one run per point, so there are no error bars, and the small differences at 8,301–33,204 letters should be read with that in mind.

### The hardest letters

| Letter | Validation accuracy |
|---|---|
| ذ | 70.6% (60 / 85) |
| د | 71.6% (63 / 88) |
| ن | 83.1% (147 / 177) |
| غ | 83.7% (144 / 172) |
| ع | 84.4% (146 / 173) |
| ف | 86.7% (150 / 173) |

Several of the weakest letters have a close neighbor that differs mainly by dots (ذ / د, غ / ع, ن / ت). That is a plausible explanation, and the notebook's most-confused-pairs table (Section 6) shows which pairs are actually being mixed up.

### How to read these numbers

- **Validation numbers are slightly optimistic.** The validation set was used for early stopping, learning-rate scheduling and picking a recipe. The learning-curve and per-letter results are validation-only.
- **Letters from the same child can appear in both sets.** The Hijja CSVs contain only pixels and labels, so the split cannot be made by writer. New writers, such as booth visitors, may do worse.
- **Hijja is not a screen.** Accuracy on children's handwritten forms does not guarantee the same accuracy on drawings made on a tablet or with a mouse.
- **Not comparable to the course baseline.** The first part of the course project compared two small 2-convolution CNNs (137,821 parameters), trained without and with augmentation, and reported test accuracies of 72.42% and 75.73%. This model is larger, uses different preprocessing and is scored on validation data, so its 91.8% should not be set directly against those numbers.

## Repository layout

```
abjad-cnn/
├── notebooks/abjad_cnn.ipynb      # data, preprocessing, model, training, analysis, export
├── figures/                       # figures used in this README
├── results/                       # CSVs of the numbers reported above
├── docs/images/                   # demo screenshots
├── requirements.txt
└── README.md
```

## Run it

The notebook needs a GPU to train in a reasonable time. The two main training runs took about 13–15 minutes each on a Colab GPU, and the full notebook takes roughly an hour.

1. Open `notebooks/abjad_cnn.ipynb` in [Google Colab](https://colab.research.google.com/) (*Runtime → Change runtime type → T4 GPU*), or locally with `pip install -r requirements.txt` and Jupyter.
2. Run all cells. The dataset is downloaded with `kagglehub`, which may ask you to sign in to Kaggle. On Colab, outputs go to `MyDrive/abjad_outputs`; locally, to `./outputs`.
3. To try your own drawings, run Section 9: upload images on Colab, or put PNG/JPG files in a `my_drawings/` folder.

The dataset is not included in this repository. Please get it from the source and follow its terms.

## Data and citation

Hijja was introduced in:

> Najwa Altwaijry and Isra Al-Turaiki. *Arabic handwriting recognition system using convolutional neural network.* Neural Computing and Applications, 2020. [doi:10.1007/s00521-020-05070-8](https://doi.org/10.1007/s00521-020-05070-8)

## Team

Built by:
- Hessah Alohali
- [Amal Alsaadoun] (https://github.com/Amal-AlSaadoun)
- [Najla Almotairy] (https://github.com/onajo)
- [Fatmah Almutairi] (https://github.com/fatmah25)

for CSC462 (Machine Learning), King Saud University, Fall 2026.
