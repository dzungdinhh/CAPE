import numpy as np

from .masks import compute_raw_mask_cost


def compute_metrics(
    dataset, logits, y_test_np, prediction_mask, mod_cost, acquired_masks
):
    valid = (y_test_np.sum(axis=-1) > 0) & prediction_mask
    correct = logits[valid].argmax(axis=-1) == y_test_np[valid].argmax(axis=-1)
    return {
        "accuracy": float(correct.mean()),
        "avg_cost": compute_raw_mask_cost(acquired_masks, mod_cost),
        "n_test": len(logits),
    }
