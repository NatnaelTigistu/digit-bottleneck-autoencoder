# How Small Can the Representation Be?
Fully connected autoencoder (64-32-d-32-64), d = 2, 8, 16, minimizing MSE = mean((x - x_hat)^2).

Data: `data/digits_autoencoder.csv` (1,797 images; 1,257 / 270 / 270; pixels 0-16, divided by 16).

    pip install -r requirements.txt
    python src/train.py                    # assignment data
    python src/train.py --mode synthetic   # development only, writes to development_results/
    python -m unittest discover tests

Settings: seed 42, 300 epochs, batch 64, Adam lr 0.001, best validation checkpoint (earliest on ties), CPU.
Tested with Python 3.12.16, torch 2.15.0+cpu, matplotlib 3.11.2.

| d | parameters | test MSE |
|--:|--:|--:|
| 2 | 4,354 | 0.03793 |
| 8 | 4,744 | 0.01584 |
| 16 | 5,264 | 0.00864 |

Layout: `src/` code, `tests/`, `notebooks/`, `results/`, `figures/`, `report/`, `presentation/`.
Limitations: one seed, shallow dense network, MSE only, no classification test.

References: scikit-learn Digits dataset (`load_digits`) and PyTorch Optimization Tutorial.
Disclosure: Built with standard PyTorch and Matplotlib APIs; AI coding assistance was used for drafting, verification, and documentation review.
