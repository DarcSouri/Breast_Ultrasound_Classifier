# Breast_Ultrasound_Classifier
A small convolutional neural network that classifies breast ultrasound images as malignant or normal/benign, trained on BreastMNIST. This is my first image project, built to practice Conv2d layers, mini-batch training, and honest evaluation on imbalanced data.  This is a learning project, not a clinical tool.


## Contents

| File | What it is |
|---|---|
| `breast_cancer_image_classifier.py` | Data loading, CNN, training loop with early stopping, evaluation, and cutoff selection |

## Data

[BreastMNIST](https://medmnist.com/) from the MedMNIST collection: 780 grayscale breast ultrasound images at 28×28 pixels, with a fixed split.

| Split | Images |
|---|---|
| Train | 546 |
| Validation | 78 |
| Test | 156 |

Labels: `0` = malignant, `1` = normal/benign. In the training set there are 147 malignant and 399 normal/benign images (27% malignant), so always predicting "normal/benign" scores about 0.73 accuracy. Because of this, accuracy alone is misleading, and I report the fraction of malignant images caught separately, plus AUC.

## Method

- Pixel values scaled to 0-1 with `ToTensor()`, batches of 32 through `DataLoader`
- CNN with 2,033 parameters:
  - `Conv2d(1, 8, 3, padding=1)` → ReLU → `MaxPool2d(2)`
  - `Conv2d(8, 16, 3, padding=1)` → ReLU → `MaxPool2d(2)`
  - flatten (16 × 7 × 7 = 784 features) → `Linear(784, 1)`
- `BCEWithLogitsLoss`, Adam with learning rate 0.001
- Model selection on the validation set only; the test set is used for reporting

## Results

All numbers are on the 28×28 images, from single runs. Each row is a separate training run, so differences come partly from the random starting weights.

| Run | Test acc. | Test AUC | Test malignant caught | Test benign caught |
|---|---|---|---|---|
| 20 epochs | 0.814 | 0.861 | 0.452 | 0.947 |
| ~200 epochs | 0.833 | 0.859 | 0.595 | 0.921 |
| Early stopping on validation loss (best epoch 75 of 100) | 0.840 | 0.824 | 0.524 | 0.956 |

Training metrics for the same runs show the effect of training length: train AUC rose from 0.893 (20 epochs) to 0.978 (~200 epochs), while test AUC stayed about the same (0.861 vs 0.859).

**Decision cutoff:** I also chose the cutoff on the validation set (maximizing the sum of the two class rates) instead of using 0.5. For one early-stopped model the chosen cutoff was 0.572, and on the test set it changed very little:

| Cutoff | Test acc. | Malignant caught | Benign caught |
|---|---|---|---|
| 0.5 | 0.827 | 0.500 | 0.947 |
| 0.572 | 0.827 | 0.524 | 0.939 |

## What this shows

- The model uses the image content: it beats the 0.73 baseline, and its training loss falls clearly below the loss of a model that only knows the class proportions.
- It is far from good at the clinically important part: at the default cutoff it catches only about half of the malignant images.
- Training longer made the model fit the training images better (train AUC 0.98) without improving test AUC, which is the start of overfitting. Early stopping did not improve the test results either, so with 546 small images and 2,033 parameters, training length does not look like the main limit.
- Moving the cutoff made almost no difference, so the model's probabilities were not strongly skewed toward the majority class. The limit is how well it separates the two classes (test AUC 0.82-0.86).

## What I learned

- How `Conv2d`, padding, stride, and pooling change tensor shapes, and how to check each shape before training
- Mini-batch training with `DataLoader`, and why batch losses must be weighted by batch size to get an epoch average
- Using a validation set to make choices (epochs, cutoff) and keeping the test set for reporting
- Early stopping by saving and restoring the best weights with `state_dict`
- Why accuracy, per-class rates, and AUC tell different parts of the story on imbalanced data

## Limitations

- Results come from single runs. Run-to-run differences of a few test images (for example 0.814 vs 0.840 accuracy) are within noise, and I did not repeat the experiments over several seeds.
- The validation and test sets are small (78 and 156 images), and only about a quarter of each is malignant, so each malignant image moves the malignant rate by several percentage points.
- I looked at the test results several times while experimenting, so they are not a perfectly untouched estimate.
- 28×28 ultrasound images discard a lot of detail, and BreastMNIST is ultrasound, not microscopy.
- No data augmentation, no larger image sizes, and no loss weighting were tried.

## Possible next steps

- Data augmentation (flips and small rotations) on the training set
- Higher-resolution versions of BreastMNIST with a deeper network
- Repeat comparisons over several seeds and average
- Weight the loss toward the malignant class
- Extend the same pipeline to 3D images with `Conv3d` (for example NoduleMNIST3D)

## How to run

**Requirements:** Python 3, `torch`, `torchvision`, `medmnist`, `scikit-learn`, `numpy`

```
pip install torch torchvision medmnist scikit-learn numpy
python breast_cancer_image_classifier.py
```

The dataset downloads automatically to `~/.medmnist` the first time.

**If the download fails with `CERTIFICATE_VERIFY_FAILED` (macOS, Python from python.org):** run the "Install Certificates" script that comes with your Python install, or download the file manually:

```
mkdir -p ~/.medmnist
curl -L -o ~/.medmnist/breastmnist.npz "https://zenodo.org/records/10519652/files/breastmnist.npz?download=1"
md5 ~/.medmnist/breastmnist.npz
```

The checksum should be `750601b1f35ba3300ea97c75c52ff8f6`.

## Data source

Yang et al., MedMNIST v2 (BreastMNIST is derived from the Breast Ultrasound Images dataset by Al-Dhabyani et al.)
