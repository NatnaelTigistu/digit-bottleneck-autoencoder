import sys
import tempfile
import unittest
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from autoencoder import Autoencoder
from data import PIXELS, load
from train import train


class Tests(unittest.TestCase):
    def test_shapes_range_parameters_gradients(self):
        for d, n in [(2, 4354), (8, 4744), (16, 5264)]:
            m = Autoencoder(d)
            self.assertEqual(sum(p.numel() for p in m.parameters()), n)
            for x in (torch.zeros(64, 64), torch.ones(64, 64), torch.full((1, 64), 0.5)):
                y = m(x)
                self.assertEqual(y.shape, x.shape)
                self.assertEqual(m.encoder(x).shape, (len(x), d))
                self.assertTrue(((y >= 0) & (y <= 1)).all())
            ((m(x) - x) ** 2).mean().backward()
            self.assertTrue(all(p.grad is not None for p in m.parameters()))

    def test_configurable_architecture(self):
        m = Autoencoder(8, input_dim=784, hidden=(256, 128))
        x = torch.rand(5, 784)
        self.assertEqual(m.encoder(x).shape, (5, 8))
        self.assertEqual(m(x).shape, x.shape)

    def test_bad_inputs(self):
        for x in (torch.zeros(2, 63), torch.full((1, 64), float("nan"))):
            with self.assertRaises(ValueError):
                Autoencoder(2)(x)

    def test_bad_csv(self):
        head = ",".join(["sample_id", "split", *PIXELS])
        row = lambda s, v: ",".join(["1", s] + [v] * 64)
        cases = ["sample_id,split\n1,train", f"{head}\n{row('dev', '0')}",
                 f"{head}\n{row('train', '17')}", f"{head}\n{row('train', 'nan')}", head]
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "x.csv"
            for text in cases:
                p.write_text(text)
                with self.assertRaises(ValueError):
                    load(p, {"train": 1})

    def test_reproducible_and_earliest_best(self):
        x = torch.rand(64, 64, generator=torch.Generator().manual_seed(0))
        a, b = train(2, x, x, epochs=30), train(2, x, x, epochs=30)
        self.assertEqual(a[1], b[1])
        self.assertEqual(a[2], min(a[1], key=lambda r: (r[3], r[1]))[1])
        self.assertEqual(len(a[1]), 30)


if __name__ == "__main__":
    unittest.main()
