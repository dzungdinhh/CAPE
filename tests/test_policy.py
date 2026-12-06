import unittest
from pathlib import Path
import tempfile

import numpy as np

from cape.deployment import vectorized_select_plan_batch, vectorized_time_payloads
from cape.masks import compute_raw_mask_cost, initial_masks
from cape.policy import load_policy, save_policy, policy_identity, settings
from cape.predictor import add_time_pointer


class Acquisition(unittest.TestCase):
    def test_replan_after_earliest_valid_actions(self):
        # Feature-major order: three visits per modality. At visit 1 the
        # later observation is still hidden. At visit 2 choose the empty plan.
        times = np.tile(np.arange(3), 2)
        x = np.array([[1, 2, 3, 4, 5, 6]])
        available = np.array([[True, True, True, False, True, False]])
        before = initial_masks(x, np.ones(2), 0, 3, 2, available)
        np.testing.assert_array_equal(before, [[1, 0, 0, 0, 0, 0]])
        for visit, plan in [(1, [1, 1, 1, 1, 1, 1]), (2, [0, 1, 0, 0, 0, 0])]:
            state = dict(
                centroids=np.zeros((1, 2)), clusters=[{"top_plan_templates": [plan]}]
            )
            payload = vectorized_time_payloads(
                {"cluster_cache": {"by_time": {visit: state}}}, times
            )[visit]
            step = vectorized_select_plan_batch(
                payload, np.zeros((1, 2)), before, visit, times, 3, 1, available
            )
            np.testing.assert_array_equal(step["mask_after"], [[1, 1, 0, 0, 1, 0]])
            self.assertEqual(bool(step["done_after_step"][0]), visit == 2)
            self.assertEqual(step["event_code"][0], visit)
            before = step["mask_after"]
        self.assertEqual(compute_raw_mask_cost(before, [0.5, 2]), 3.0)

    def test_predictor_sees_only_prefix_and_valid_targets(self):
        x = np.arange(1, 7).reshape(1, 3, 2)
        y = np.array([[[1, 0], [0, 0], [0, 1]]])
        examples, targets = add_time_pointer(x, y, 3)
        np.testing.assert_array_equal(
            examples, [[1, 0, 0, 2, 0, 0, 0], [1, 3, 5, 2, 4, 6, 2]]
        )
        np.testing.assert_array_equal(targets, [[1, 0], [0, 1]])

    def test_cache_checks_alpha_and_embedding(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            predictor = base / "predictor"
            embedding = base / "embedding"
            predictor.write_bytes(b"fixed predictor")
            embedding.write_bytes(b"fixed embedding")
            identity = policy_identity(
                "synthetic", settings("synthetic", 0.03, 2), predictor, embedding, 0, 2
            )
            path = base / "policy.npz"
            save_policy(
                path,
                {"num_time": 10, "alpha_used_in_objective": 0.03, "by_time": {}},
                identity,
            )
            self.assertEqual(load_policy(path, 0.03, identity)["num_time"], 10)
            with self.assertRaises(ValueError):
                load_policy(path, 0.02, identity)
            with self.assertRaises(ValueError):
                load_policy(path, 0.03, dict(identity, embedding_sha256="wrong"))
