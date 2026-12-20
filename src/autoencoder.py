from torch import nn


class Autoencoder(nn.Module):
    """64 -> 32 -> d -> 32 -> 64"""

    def __init__(self, latent_dim):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, latent_dim))
        self.decoder = nn.Sequential(nn.Linear(latent_dim, 32), nn.ReLU(),
                                     nn.Linear(32, 64), nn.Sigmoid())

    def forward(self, x):
        if x.ndim != 2 or x.shape[1] != 64:
            raise ValueError("Expected shape (batch, 64)")
        if not x.isfinite().all():
            raise ValueError("Input contains non-finite values")
        return self.decoder(self.encoder(x))
