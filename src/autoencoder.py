from torch import nn


class Autoencoder(nn.Module):
    """input -> hidden... -> d -> ...hidden reversed -> input. Default: 64 -> 32 -> d -> 32 -> 64."""

    def __init__(self, latent_dim, input_dim=64, hidden=(32,)):
        super().__init__()
        self.input_dim = input_dim
        sizes = [input_dim, *hidden]
        enc = [m for i, o in zip(sizes, sizes[1:]) for m in (nn.Linear(i, o), nn.ReLU())]
        self.encoder = nn.Sequential(*enc, nn.Linear(sizes[-1], latent_dim))
        rev = [latent_dim, *reversed(hidden)]  # decoder is built after the encoder, so init order is fixed
        dec = [m for i, o in zip(rev, rev[1:]) for m in (nn.Linear(i, o), nn.ReLU())]
        self.decoder = nn.Sequential(*dec, nn.Linear(hidden[0], input_dim), nn.Sigmoid())

    def forward(self, x):
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError(f"Expected shape (batch, {self.input_dim})")
        if not x.isfinite().all():
            raise ValueError("Input contains non-finite values")
        return self.decoder(self.encoder(x))
