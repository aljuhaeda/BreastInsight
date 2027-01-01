# BreastInsight — CNN for Breast Ultrasound Image Classification

A Convolutional Neural Network that classifies breast ultrasound images into three categories: **normal, benign, and malignant**. Version 2 fine-tunes a pretrained EfficientNetV2-B0 on the BUSI dataset and recognises **85% of malignant scans** at **77% accuracy** in 5-fold cross-validation with duplicate scans kept together — see [Version 2](#version-2-duplicates-removed-pretrained-model) below.

**Live demo:** [breastinsight-aljuhaeda.streamlit.app](https://breastinsight-aljuhaeda.streamlit.app)

[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-D00000?logo=keras&logoColor=white)](https://keras.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Overview

**Problem.** Manual review of breast ultrasound images is time-consuming and requires specialist expertise. A well-tuned image classifier can act as a screening aid, flagging suspicious images for radiologist review.

**Approach.**

1. Loaded the BUSI (Breast Ultrasound Images) dataset — three classes: normal, benign, malignant — **excluding the segmentation masks** (see below).
2. Grouped the near-identical scans found by a perceptual hash so those copies stay on one side of a split, and dropped copies with conflicting labels.
3. Fine-tuned an ImageNet-pretrained EfficientNetV2-B0 with class weights and light augmentation, and retrained the original 3-layer CNN on the same folds as the comparison.
4. Evaluated with accuracy, confusion matrix, and per-class recall (recall matters most for the malignant class).

## Version 2: duplicates removed, pretrained model

BUSI contains many copies of the same scan. Of the 780 images, 319 have at least one near-identical twin (found with a perceptual hash), and 8 groups of copies even carry different class labels. A random split, as used for version 1, can put one copy in training and the other in validation.

`evaluate_v2.py` keeps each group of copies on one side, drops the 18 images whose copies disagree on the label, and runs 5-fold cross-validation on the other 762. Early stopping uses a validation part taken from the training folds, so no image is scored by a model that trained on it or on a copy the hash found. A few copies that were cropped or carry extra marks escape the hash and still cross folds; a separate check (logged in [`PROGRESS.md`](PROGRESS.md)) found that leaving them out of the scoring barely changes version 2's figures.

| | Original CNN, retrained | Version 2 |
|---|---|---|
| Accuracy | 64.7% (60.5–68.7) | **77.0%** (73.2–80.8) |
| Average recall over classes | 52.9% (48.6–57.3) | **78.5%** (74.4–82.3) |
| Malignant recall | 58.3% (50.8–65.5) | **85.3%** (79.7–90.4) |
| Normal recall | 18.3% (8.9–28.8) | **77.1%** (67.5–85.4) |
| Benign recall | **82.0%** (77.5–86.0) | 73.1% (67.7–78.5) |

Brackets are 95% bootstrap intervals over groups of copies. Always answering "benign" scores 56.0% accuracy. The trade-off is more false alarms: 86 of 427 benign scans are called malignant, against 56 for the original CNN. All figures are in [`results_v2.json`](results_v2.json). The original CNN was retrained as it was, without class weights or augmentation, so the gain belongs to the whole recipe, not to pretraining alone. The shipped `BreastInsight_v2.h5` is one more model trained the same way, so the table describes the method, not that exact file.

**Version 1** (`BreastInsight.ipynb`, `BreastInsight.h5`) reported 69% validation accuracy with recall 0.91 benign, 0.47 malignant and 0.14 normal, on the random split described above.

## Data Integrity Fix: masks were being trained on

The original notebook pointed `image_dataset_from_directory` directly at `Dataset_BUSI_with_GT/`, which holds each ultrasound scan **alongside its segmentation mask** (`*_mask.png`). Globbing that folder pulls in all **1578** files — 780 real ultrasound images plus **798 binary masks** — and the model was trained and evaluated on that mixed set as if every file were a genuine 3-class ultrasound image. Masks carry none of the texture information the classifier actually needs, so this corrupted both training and every accuracy figure the notebook reported, including the headline "87% test accuracy" claim, which does not correspond to any number the notebook actually produced.

A second, independent bug compounded this: the classification-report cell built `true_labels` and `predicted_labels` from **two separate iterations** over the shuffled validation `tf.data.Dataset`. Each iteration reshuffles, so the two lists were drawn in different orders and no longer corresponded to the same images — which is why the old notebook showed a nonsensical 46% classification-report accuracy against a 70% `model.evaluate()` accuracy on the very same data.

Both are fixed in the current notebook: a `clean_dataset/` copy is built with masks filtered out before training, and true/predicted labels are now collected in a single aligned pass. The version 1 numbers above are the shipped `BreastInsight.h5` on that notebook's validation split.

## Tech Stack

- **Python**, **Jupyter Notebook**
- **TensorFlow / Keras** — CNN and EfficientNetV2-B0 models, callbacks
- **scikit-learn**, **SciPy** — grouped cross-validation, duplicate detection
- **NumPy**, **Matplotlib** — array handling and evaluation plots
- **PIL / OpenCV** — image I/O and preprocessing

## Dataset

Source: [Breast Ultrasound Images Dataset (BUSI) — Kaggle](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset)

- 780 images across 3 classes: normal, benign, malignant
- Grayscale ultrasound scans with ground-truth masks

## Model Architecture

**Version 2:** EfficientNetV2-B0 pretrained on ImageNet, with average pooling, dropout (0.3) and a linear output for 3 classes. The new output layer is trained first, then the last blocks are fine-tuned. Horizontal flips and small shifts are the only augmentation. It takes raw 0–255 pixels.

**Version 1:** 3-layer CNN — Conv2D → MaxPool blocks with ReLU, dropout regularization, and a dense linear output for 3-way classification. Trained with the Adam optimizer and sparse categorical cross-entropy loss (`from_logits=True`). The first layer is a `Rescaling(1./255)` layer, so the model expects raw 0–255 pixel input — do not pre-normalize images before calling `predict`.

## Project Structure

```
BreastInsight/
├── BreastInsight.ipynb    # End-to-end notebook: preprocessing, training, evaluation
├── BreastInsight.h5       # Version 1 model
├── evaluate_v2.py         # Version 2: duplicate-safe cross-validation and training
├── results_v2.json        # Version 2 results
├── BreastInsight_v2.h5    # Version 2 model, used by the demo
├── app.py                 # Streamlit demo
├── LICENSE
└── README.md
```

## Getting Started

**1. Clone the repo**

```bash
git clone https://github.com/aljuhaeda/BreastInsight.git
cd BreastInsight
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

`requirements.txt` is a pinned freeze of the exact environment (Python 3.11) that the 69.2% accuracy claim was independently reproduced in — see PROGRESS.md's verification log. Version 2 ran in the same environment. Since then only security updates were made (Pillow, urllib3, certifi) and Streamlit was pinned.

**3. Download the dataset**

Download the [BUSI dataset](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset) and place it in `Dataset_BUSI_with_GT/` at the project root (masks and all — the notebook filters them out for you).

**4. Open the notebook**

```bash
jupyter notebook BreastInsight.ipynb
```

Run all cells to reproduce preprocessing, training, and evaluation. The early cells build a `clean_dataset/` copy with `*_mask.png` files excluded — training happens on that copy, not on `Dataset_BUSI_with_GT/` directly.

For version 2, build `clean_dataset/` that way first, then run `python evaluate_v2.py --fold 0` to `--fold 4` (5–8 minutes each on a laptop CPU), `--summary` and `--ship`.

## Inference on a New Image

```python
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np

model = load_model("BreastInsight_v2.h5")
# Resize with PIL, as in training; load_img resizes differently and changes some predictions.
img = Image.open("your_image.png").convert("RGB").resize((224, 224))
# Do NOT divide by 255 here — the model rescales 0-255 input itself.
x = np.expand_dims(np.asarray(img), axis=0)
pred = model.predict(x)
class_names = ["benign", "malignant", "normal"]
print(class_names[np.argmax(pred)])
```

## Limitations

- **Small, imbalanced dataset (780 images: 437 benign / 210 malignant / 133 normal)** from one source — generalization to different imaging equipment or populations is not guaranteed, and the files carry no patient IDs, so different scans of one patient may still sit on both sides of a split.
- **Malignant recall (85%) is not screening-grade.** The model still misses about 1 in 7 malignant scans, and about 1 in 3 of its malignant calls are wrong.
- **Possible shortcuts.** Many scans carry measurement marks and text drawn on the image. Whether the model leans on them has not been tested.
- **Not for clinical use** — this is a research/educational project. Any real-world screening decision requires validation on much larger, multi-site datasets and regulatory approval.

## License

MIT. See [LICENSE](LICENSE).

## Author

**Zul Iflah Al Juhaeda** — [LinkedIn](https://linkedin.com/in/aljuhaeda) · [GitHub](https://github.com/aljuhaeda)
