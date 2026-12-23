# How Small Can the Representation Be?

## 1. Problem and objective
I wanted to know how much of an 8×8 handwritten digit survives when I squeeze its 64 pixels into 2, 8 or 16 numbers. An autoencoder suits this because the image is its own target, so I need no labels. The encoder compresses, the decoder rebuilds, and I measure the gap.

## 2. Dataset and preprocessing
I started by inspecting `digits_autoencoder.csv`. It had 1,797 rows, unique sample IDs, 64 pixel columns ranging from 0 to 16, and a fixed split of 1,257 train, 270 validation and 270 test images. I kept that split, divided the pixels by 16, and left `sample_id` and `split` out of the model. I read the file with Python's `csv` module, since this small job did not need pandas.

## 3. Architecture and training
I wrote one class, `64 → 32 → d → 32 → 64`, with ReLU on the hidden layers, a linear latent layer, and a sigmoid output. Only `d` changes across runs:

- **Layer sizes:** A symmetric single hidden layer of 32 units keeps the encoder and decoder capacity fixed across all three models so that `d` is the only structural difference.
- **Activations:** ReLU provides cheap non-linearity in the hidden layers; a linear bottleneck leaves the latent code `z` unconstrained; and Sigmoid bounds reconstructed pixels to `[0, 1]`, matching the normalized input range.
- **Optimizer, learning rate, and objective:** Adam with learning rate `0.001` gives stable adaptive updates over a 300-epoch budget without tuning a learning-rate schedule, and pixel-wise MSE (`mean((x - x̂)² )`) directly optimizes the held-out evaluation metric.

I trained each model from scratch for 300 epochs with batch size 64, seed 42, Adam (learning rate 0.001) and MSE, shuffling with a seeded permutation. I kept the weights from the epoch with the lowest validation MSE, taking the earlier one on a tie. The test set played no part in this.

When I checked the parameter counts, they did not match the 4,192 + 66d in my planning notes. Working through the layers again, the d → 32 layer has 32d + 32 parameters, not 33d. The correct total is **4,224 + 65d**, which PyTorch confirms.

## 4. Results

| Latent | Parameters | Best epoch | Validation MSE | Test MSE |
|---:|---:|---:|---:|---:|
| 2 | 4,354 | 298 | 0.04111 | 0.03793 |
| 8 | 4,744 | 299 | 0.01729 | 0.01584 |
| 16 | 5,264 | 300 | 0.00907 | 0.00864 |

![Training curves](../figures/training_curves.png)

![Test MSE](../figures/test_mse_comparison.png)

Going from 2 to 8 cut test MSE by about 58% (`0.03793` to `0.01584`), and going from 8 to 16 cut it by another 45% (to `0.00864`). For scale, always predicting the average training image gives 0.0729.

Training and validation loss stayed close, so I saw no sign of overfitting. Unlike a short 30-epoch run where `d = 8` (`0.03242` test MSE) and `d = 16` (`0.03260`) appear tied, training for 300 epochs clearly separates all three bottleneck sizes.

## 5. Reconstruction analysis

![Reconstructions](../figures/reconstruction_comparison.png)

At d = 2 the outputs look like blurred, generic shapes and most individual strokes are gone. At d = 8 the main outline returns, and at d = 16 sharp stroke edges and contrast are recovered.

| Sample ID | d = 2 | d = 8 | d = 16 |
|---:|---:|---:|---:|
| 1264 | 0.1010 | 0.0477 | 0.0156 |
| 1729 | 0.0874 | 0.0231 | 0.0133 |

These were the two worst images at d = 2. In 1264, the narrow left-shifted vertical stroke is smeared into the center at d = 2 and still slightly blurred at d = 8, before snapping into place at d = 16. In 1729, the middle horizontal bar and lower curve blur into an indistinct blob at d = 2, and become progressively sharper at d = 8 and d = 16.

The smallest test IDs, 5 (`0.0463` → `0.0219` → `0.0104`) and 13 (`0.0215` → `0.0110` → `0.0092`), also improved monotonically as latent dimension increased.

## 6. Limitations, downstream evaluation, and conclusion
This is one seed on a small, low-resolution dataset with a single shallow fully connected design that ignores 2D spatial neighbourhoods. MSE averages pixel differences and need not match what looks right to a person.

Because digit labels are omitted, low reconstruction MSE alone does not prove that the latent vectors are useful for downstream tasks. To claim that the representations help **classification**, one would need to freeze the trained encoder, extract `z = encoder(x)` for each split, train a simple supervised classifier (such as logistic regression or k-NN) using ground-truth digit labels on the training set, and compare held-out test accuracy against a raw-pixel baseline. To claim they help **retrieval**, one would measure label-based k-NN or cosine-similarity precision@k / recall@k in latent space on the test set and compare against raw-pixel retrieval.

Within these limits, 2 numbers were too few, 8 recovered the main structure, and 16 further halved the test MSE at 300 epochs.

## 7. References and disclosure
- **Dataset:** scikit-learn Digits dataset (`sklearn.datasets.load_digits`; Alpaydin & Kaynak, UCI Optical Recognition of Handwritten Digits).
- **Framework tutorial:** PyTorch Optimization Tutorial (`https://pytorch.org/tutorials/beginner/basics/optimization_tutorial.html`).
- **Disclosure:** Built with standard PyTorch and Matplotlib APIs; AI coding assistance was used for drafting, verification, and documentation review.
