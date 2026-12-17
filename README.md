# Abjad (أبجد)

**Recognizing children's handwritten Arabic letters with a convolutional neural network.**

<p align="center">
  <img width="48%" alt="Abjad web demo: drawing a letter on the canvas" src="https://github.com/user-attachments/assets/3b8f30b6-2736-4d57-a920-58a546707398" />
  <img width="48%" alt="Abjad web demo: the predicted letter" src="https://github.com/user-attachments/assets/96115b08-13d5-4ff1-bd08-96e261533ddb" />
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

Models were trained and selected using validation data only (seed 42). The official test split was used only after the recipe was chosen on validation.

### Choosing a recipe

| Recipe | Validation accuracy | Macro recall | Epochs | Training time (GPU) |
|---|---|---|---|---|
| `aug_moderate` | **91.94%** | 91.15% | 65 | 11.0 min |
| `aug_strong` | 91.54% | 90.65% | 65 | 10.8 min |

`aug_moderate` is the selected model. The 0.40-point gap is about 19 letters out of 4,729 in a single run. When we repeated training, each recipe's validation accuracy moved by several tenths of a point (`aug_strong` ranged from 91.0% to 91.8%), so the two recipes are effectively tied. Both used the full 65 epochs without early stopping, so longer training might help.

### Final result on the test split

The selected model, 'aug_moderate', was evaluated once on the official Hijja test split (9,501 letters), after selection on validation.

| Metric | Validation | Test |
|---|---|---|
| Accuracy | 91.94% | **92.00%** (±0.55%) |
| Macro recall | 91.15% | 91.34% |

Test accuracy is within a tenth of a point of validation accuracy, so choosing the recipe on the validation set did not noticeably inflate it. The ± value is a 95% interval that reflects only the size of the test set, not variation between training runs.

### Augmentation helped at every size, most at 3,320 letters

![Learning curve: validation and training error against training-set size, with and without augmentation](figures/learning_curve.png)

| Training letters | Validation error, no augmentation | Validation error, with augmentation | Gain |
|---|---|---|---|
| 1,660 | 39.10% | 37.03% | 2.1 points |
| 3,320 | 22.10% | 15.08% | 7.0 points |
| 8,301 | 13.60% | 11.59% | 2.0 points |
| 16,602 | 11.52% | 10.13% | 1.4 points |
| 33,204 | 8.80% | 8.06% | 0.7 points |

Augmentation lowered validation error at every training size, by 7.0 points at 3,320 letters and by 0.7 points with the full training set. Without augmentation the model nearly memorizes small training sets (0.2% training error at 3,320 letters against 22.1% validation error). At 1,660 letters the augmented model was still underfitting when it reached the 65-epoch limit (21% training error), so its gain there is probably understated. These are single runs without error bars, so the 0.7-point gain at full size is small and could change with another seed.

### The hardest letters

| Letter | Validation accuracy | Test accuracy |
|---|---|---|
| ذ | 70.6% (60 / 85) | 71.9% (123 / 171) |
| د | 72.7% (64 / 88) | 77.5% (138 / 178) |
| ن | 83.1% (147 / 177) | 87.9% (313 / 356) |
| ع | 83.8% (145 / 173) | 83.3% (290 / 348) |
| غ | 85.5% (147 / 172) | 87.8% (303 / 345) |
| ف | 86.7% (150 / 173) | 86.2% (299 / 347) |

The two weakest letters, the first two rows above, are the same in both splits. They also have about half as many examples as most letters (about 85 against about 175 per letter in the validation set), which may contribute.

The ten most frequent confusions on the validation set:

| True letter | Predicted as | Times |
|---|---|---|
| غ | ف | 12 |
| د | ل | 9 |
| ت | ن | 9 |
| س | ص | 8 |
| ع | م | 8 |
| ع | ح | 7 |
| ذ | ز | 7 |
| ذ | ن | 7 |
| ق | ف | 7 |
| ت | ث | 7 |

Several of these pairs differ mainly by dots or small stroke details.

The dataset files have no writer IDs, so the train/validation split is random by letter, not by child; accuracy on new writers may be lower.

## Repository layout

```
abjad-cnn/
├── notebooks/abjad_cnn.ipynb      # data, preprocessing, model, training, analysis, export
├── figures/                       # figures used in this README
├── results/                       # CSVs of the numbers reported above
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
- [Amal Alsaadoun](https://github.com/Amal-AlSaadoun)
- [Najla Almotairy](https://github.com/onajo)
- [Fatmah Almutairi](https://github.com/fatmah25)

for CSC462 (Machine Learning), King Saud University, Fall 2026.
