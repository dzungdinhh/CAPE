import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cape.synthetic import generate, running_labels


class SyntheticData(unittest.TestCase):
    def test_paper_example(self):
        digits, counts, expected = (
            np.array(list(value), dtype=int)
            for value in ("1010220110", "2101021010", "0011333444")
        )
        np.testing.assert_array_equal(running_labels(digits, counts), expected)

    def test_archived_split_contents_and_order(self):
        hashes = {
            "train": "286be7cb868239d32354ee9c7660ac1355364cb2e278b213aa7b1a190bbdac1c",
            "val": "deb9a84b7b43b6a33c7a994b180dc9c7b62fed3788777a49eefba29e5ce65117",
            "test": "b2d669f27dab77325917d210c12b315a2bc51f6596aee00422cd4acea4d3fa61",
        }
        with tempfile.TemporaryDirectory() as directory:
            generate(Path(directory))
            for split, expected in hashes.items():
                with (
                    self.subTest(split=split),
                    np.load(Path(directory) / f"{split}.npz") as data,
                ):
                    hash_value = hashlib.sha256(data["x"].astype("<f8").tobytes())
                    hash_value.update(data["y"].astype("<i8").tobytes())
                    self.assertEqual(hash_value.hexdigest(), expected)

    def test_paper_mode_includes_consecutive_zeros(self):
        with tempfile.TemporaryDirectory() as directory:
            generate(Path(directory), mode="paper")
            with np.load(Path(directory) / "train.npz") as data:
                counter = data["x"][:, :, 1]
                zero = counter == counter.min()
                self.assertTrue(np.any(zero[:, :-1] & zero[:, 1:]))
