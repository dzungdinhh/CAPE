import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cape.models import load_keras_compat_model, load_siamese_embedding_tower
from cape.policy import ROOT, evaluate, load_policy, policy_identity, settings
from cape.synthetic import generate


class ArchivedPolicy(unittest.TestCase):
    def test_earliest_visit_rollout_on_held_out_digits(self):
        alpha = 0.03
        base = ROOT / "checkpoints/synthetic"
        predictor = base / "predictor.h5"
        embedding = base / "siamese_synthetic_0.03.h5"
        config = settings("synthetic", alpha, 2)
        identity = policy_identity("synthetic", config, predictor, embedding, 0, 2)
        cache = load_policy(base / "policy_0.03.npz", alpha, identity)
        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp)
            generate(data)
            metrics, masks, _ = evaluate(
                "synthetic",
                data,
                config,
                load_keras_compat_model(predictor),
                load_siamese_embedding_tower(embedding),
                cache,
            )
        self.assertEqual(metrics["accuracy"], 9500 / 12000)
        self.assertAlmostEqual(metrics["avg_cost"], 8537 / 1200)
        digest = hashlib.sha256(masks.astype(np.int8).tobytes()).hexdigest()
        self.assertEqual(
            digest, "517694356565e065ef5c8977aebd09c8ea7a71c8e50dcdd9620e77a93c58e985"
        )
