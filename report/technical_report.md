# How Small Can the Representation Be?

## 1. Problem and objective
I wanted to know how much of an 8×8 handwritten digit survives when I squeeze its 64 pixels into 2, 8 or 16 numbers. An autoencoder suits this because the image is its own target, so I need no labels. The encoder compresses, the decoder rebuilds, and I measure the gap.

## 2. Dataset and preprocessing
I started by inspecting `digits_autoencoder.csv`. It had 1,797 rows, unique sample IDs, 64 pixel columns ranging from 0 to 16, and a fixed split of 1,257 train, 270 validation and 270 test images. I kept that split, divided the pixels by 16, and left `sample_id` and `split` out of the model. I read the file with Python's `csv` module, since this small job did not need pandas.

## 3. Architecture and training
I wrote one class, `64 → 32 → d → 32 → 64`, with ReLU on the hidden layers, a linear latent layer, and a sigmoid output. Only `d` changes across runs:

- **Layer sizes:** A symmetric single hidden layer of 32 units keeps the encoder and decoder capacity fixed across all three models so that `d` is the only structural difference.
- **Activations:** ReLU provides cheap non-linearity in the hidden layers; a linear bottleneck leaves the latent code `z` unconstrained; and Sigmoid bounds reconstructed pixels to `[0, 1]`, matching the normalized input range.
- **Optimizer, learning rate, and objective:** Adam with learning rate `0.001` gives stable adaptive updates over a fixed 30-epoch budget without tuning a learning-rate schedule, and pixel-wise MSE (`mean((x - x̂)² )`) directly optimizes the held-out evaluation metric.

I trained each model from scratch for 30 epochs with batch size 64, seed 42, Adam (learning rate 0.001) and MSE, shuffling with a seeded permutation. I kept the weights from the epoch with the lowest validation MSE, taking the earlier one on a tie. The test set played no part in this.

When I checked the parameter counts, they did not match the 4,192 + 66d in my planning notes. Working through the layers again, the d → 32 layer has 32d + 32 parameters, not 33d. The correct total is **4,224 + 65d**, which PyTorch confirms.

## 4. Results

| Latent | Parameters | Best epoch | Validation MSE | Test MSE |
|---:|---:|---:|---:|---:|
| 2 | 4,354 | 30 | 0.05646 | 0.05313 |
| 8 | 4,744 | 30 | 0.03532 | 0.03242 |
| 16 | 5,264 | 30 | 0.03520 | 0.03260 |

![Training curves](../figures/training_curves.png)

![Test MSE](../figures/test_mse_comparison.png)

Going from 2 to 8 cut test MSE by about 39%. Going from 8 to 16 gained nothing: validation was slightly better and test slightly worse, differences too small to rank them from one seed. For scale, always predicting the average training image gives 0.0729.

Training and validation loss stayed close, so I saw no sign of overfitting. Every model's best epoch in the 30-epoch budget was the last one, which tells me they were still improving. Extending the run to 300 epochs (shown in the training curves above) confirms this and separates `d = 8` from `d = 16`: by epoch 300, validation MSE drops to `0.04111` (test `0.03793`) for `d = 2`, `0.01729` (test `0.01584`) for `d = 8`, and `0.00907` (test `0.00864`) for `d = 16`.

## 5. Reconstruction analysis

![Reconstructions](../figures/reconstruction_comparison.png)

At d = 2 the outputs look like blurred, generic shapes and most individual strokes are gone. At 8 and 16 the main outline returns.

| Sample ID | d = 2 | d = 8 | d = 16 |
|---:|---:|---:|---:|
| 1572 | 0.1221 | 0.0804 | 0.0642 |
| 732 | 0.1099 | 0.0507 | 0.0386 |

These were the two worst images at d = 2. In 1572, the thin top loop and the bright pixels at the right edge are lost at d = 2 and only partly recovered later. In 732, the upper stroke and the middle crossbar smear together at d = 2, and become more distinct with more dimensions. My guess is that both have strokes in places that are less common in the training data, but I did not test this.

The smallest test IDs, 5 and 13, showed me that more dimensions do not help every image: both had lower error at 8 than at 16.

## 6. Limitations, downstream evaluation, and conclusion
This is one seed on a small, low-resolution dataset with a single shallow fully connected design that ignores 2D spatial neighbourhoods. MSE averages pixel differences and need not match what looks right to a person.

Because digit labels are omitted, low reconstruction MSE alone does not prove that the latent vectors are useful for downstream tasks. To claim that the representations help **classification**, one would need to freeze the trained encoder, extract `z = encoder(x)` for each split, train a simple supervised classifier (such as logistic regression or k-NN) using ground-truth digit labels on the training set, and compare held-out test accuracy against a raw-pixel baseline. To claim they help **retrieval**, one would measure label-based k-NN or cosine-similarity precision@k / recall@k in latent space on the test set and compare against raw-pixel retrieval.

Within these limits, 2 numbers were too few, and 8 did about as well as 16 after 30 epochs.

## 7. References and disclosure
- **Dataset:** scikit-learn Digits dataset (`sklearn.datasets.load_digits`; Alpaydin & Kaynak, UCI Optical Recognition of Handwritten Digits).
- **Framework tutorial:** PyTorch Optimization Tutorial (`https://pytorch.org/tutorials/beginner/basics/optimization_tutorial.html`).
- **Disclosure:** Built with standard PyTorch and Matplotlib APIs; AI coding assistance was used for drafting, verification, and documentation review.
