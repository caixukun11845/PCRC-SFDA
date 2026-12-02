"""Euclidean distance used by PCG candidate discovery."""

import numpy as np
from scipy.ndimage import distance_transform_edt


def compute_dist_map(seed_mask_np):
    return distance_transform_edt(~seed_mask_np).astype(np.float32)
