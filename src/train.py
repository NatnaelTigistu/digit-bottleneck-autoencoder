"""python src/train.py [--mode assignment|synthetic]"""
import argparse
import copy
import csv
import platform
import random
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
import torch
torch.set_num_threads(1)
from autoencoder import Autoencoder
from data import load, make_synthetic

ROOT = Path(__file__).resolve().parents[1]
DIMS, EPOCHS, BATCH, SEED, LR = (2, 8, 16), 300, 64, 42, 0.001


def mse(model, x):
    with torch.no_grad():
        return ((model(x) - x) ** 2).mean().item()


def train(dim, x_train, x_val, epochs=EPOCHS, batch=BATCH, device="cpu", **arch):
    torch.set_num_threads(1)
    x_train, x_val = x_train.to(device), x_val.to(device)
    random.seed(SEED)
    torch.manual_seed(SEED)
    model = Autoencoder(dim, **arch).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    shuffle = torch.Generator().manual_seed(SEED)
    history, best = [], (float("inf"), 0, None)
    for epoch in range(1, epochs + 1):
        for idx in torch.randperm(len(x_train), generator=shuffle).split(batch):
            x = x_train[idx]
            opt.zero_grad()
            torch.nn.functional.mse_loss(model(x), x).backward()
            opt.step()
        tr, va = mse(model, x_train), mse(model, x_val)
        history.append((dim, epoch, tr, va))
        if va < best[0]:  # strict: a tie keeps the earlier epoch
            best = (va, epoch, copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    return model, history, best[1], best[0]


def save_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows([header, *rows])


def main(mode, epochs=EPOCHS):
    matplotlib.use("Agg")  # only when run as a script, so notebooks keep inline plots
    torch.use_deterministic_algorithms(True)
    if mode == "assignment":
        source, res, fig = ROOT / "data/digits_autoencoder.csv", ROOT / "results", ROOT / "figures"
    else:
        res = fig = ROOT / "development_results"
        res.mkdir(parents=True, exist_ok=True)
        source = res / "synthetic.csv"
        make_synthetic(source)
    res.mkdir(parents=True, exist_ok=True)
    fig.mkdir(parents=True, exist_ok=True)
    d = load(source)
    x_test, ids = d["test"][1], d["test"][0]
    history, table, recon, errors = [], [], {}, {}
    for dim in DIMS:
        model, h, epoch, val = train(dim, d["train"][1], d["validation"][1], epochs=epochs)
        history += h
        with torch.no_grad():
            recon[dim] = model(x_test)
        errors[dim] = ((recon[dim] - x_test) ** 2).mean(1).tolist()
        params = sum(p.numel() for p in model.parameters())
        table.append((dim, params, epoch, val, mse(model, x_test)))
        torch.save(model.state_dict(), res / f"best_{dim}.pt")

    smallest = sorted(ids)[:2]
    worst = [ids[i] for i in sorted(range(len(ids)), key=lambda i: -errors[2][i])[:2]]
    save_csv(res / "training_history.csv", ["latent_dim", "epoch", "train_mse", "val_mse"], history)
    save_csv(res / "model_comparison.csv",
             ["latent_dim", "parameters", "best_epoch", "val_mse", "test_mse"], table)
    save_csv(res / "per_image_mse.csv", ["sample_id", *[f"mse_{k}" for k in DIMS]],
             [(s, *[errors[k][i] for k in DIMS]) for i, s in enumerate(ids)])
    lines = [f"DATA: {mode}", f"python {platform.python_version()}, torch {torch.__version__}, "
             f"matplotlib {matplotlib.__version__}, device cpu",
             f"smallest ids: {smallest}", f"worst ids (d=2): {worst}",
             *[f"d={t[0]} params={t[1]} epoch={t[2]} val={t[3]:.5f} test={t[4]:.5f}" for t in table]]
    (res / "test_results.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    tag = "" if mode == "assignment" else " (SYNTHETIC)"
    fig_, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for ax, dim in zip(axes, DIMS):
        h = [r for r in history if r[0] == dim]
        ax.plot([r[1] for r in h], [r[2] for r in h], "k-", label="train")
        ax.plot([r[1] for r in h], [r[3] for r in h], "k--", label="validation")
        ax.set(title=f"Latent {dim}{tag}", xlabel="Epoch")
        ax.legend(frameon=False)
    axes[0].set_ylabel("MSE")
    fig_.tight_layout()
    fig_.savefig(fig / "training_curves.png", dpi=200)

    fig_, ax = plt.subplots(figsize=(5, 3.2))
    bars = ax.bar([str(k) for k in DIMS], [t[4] for t in table], color="black")
    ax.bar_label(bars, fmt="%.4f")
    ax.set(xlabel="Latent dimension", ylabel="Test MSE", title=f"Test reconstruction error{tag}")
    ax.margins(y=0.12)
    fig_.tight_layout()
    fig_.savefig(fig / "test_mse_comparison.png", dpi=200)

    fig_, axes = plt.subplots(4, 4, figsize=(7, 7.4))
    for row, sid in zip(axes, smallest + worst):
        i = ids.index(sid)
        images = [x_test[i], *[recon[k][i] for k in DIMS]]
        names = [f"ID {sid} original", *[f"d={k}: {errors[k][i]:.4f}" for k in DIMS]]
        for ax, img, name in zip(row, images, names):
            ax.imshow(img.reshape(8, 8), cmap="gray", vmin=0, vmax=1)
            ax.set_title(name, fontsize=9)
            ax.axis("off")
    fig_.suptitle(f"Top two rows: smallest IDs. Bottom two: worst at d=2{tag}", fontsize=10)
    fig_.tight_layout()
    fig_.savefig(fig / "reconstruction_comparison.png", dpi=200)
    plt.close("all")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["assignment", "synthetic"], default="assignment")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    args = ap.parse_args()
    main(args.mode, epochs=args.epochs)
