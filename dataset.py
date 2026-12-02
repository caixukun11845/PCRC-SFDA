"""Source-domain augmentation; target adaptation uses raw images."""

import random
import numpy as np
from scipy import ndimage
from scipy.ndimage import gaussian_filter


def random_sharpening(image):
    blurred = ndimage.gaussian_filter(image, 3)
    blurred_filter = ndimage.gaussian_filter(blurred, 1)
    alpha = random.randrange(1, 10)
    image = blurred + alpha * (blurred - blurred_filter)
    return image


class CMFRandomGenerator(object):
    """Data augmentation for CMF dataset with (n_slices, H, W) format.
    Applies the same spatial transform params to all slices for 3D consistency.
    """

    def __init__(self, SpatialAug=True, IntensityAug=True):
        self.SpatialAug = SpatialAug
        self.IntensityAug = IntensityAug

    def __call__(self, image, label):
        """
        Args:
            image: numpy array of shape (n_slices, H, W)
            label: numpy array of shape (n_slices, H, W)
        Returns:
            augmented (image, label)
        """
        image = image.copy()
        label = label.copy()
        n_slices = image.shape[0]

        # Spatial augmentation — same params for all slices
        if self.SpatialAug:
            if random.random() > 0.5:
                k = np.random.choice([0, 2])  # 只用0°和180°旋转，避免H!=W时shape变化
                axis = np.random.randint(1, 3)  # axis=1 or 2 (在H/W维度上翻转)
                image = np.flip(np.rot90(image, k, axes=(1, 2)), axis=axis).copy()
                label = np.flip(np.rot90(label, k, axes=(1, 2)), axis=axis).copy()
            elif random.random() > 0.5:
                angle = np.random.randint(-20, 20)
                for s in range(n_slices):
                    image[s] = ndimage.rotate(image[s], angle, order=0, reshape=False)
                    label[s] = ndimage.rotate(label[s], angle, order=0, reshape=False)

        # Intensity augmentation — same random params across slices
        if self.IntensityAug:
            if random.random() > 0.7:
                gamma_c = random.random() * (1.5 - 0.7) + 0.7
                do_flip = np.random.uniform() < 0.5
                for s in range(n_slices):
                    v_min, v_max = image[s].min(), image[s].max()
                    if v_min < v_max:
                        image[s] = (image[s] - v_min) / (v_max - v_min)
                        if do_flip:
                            image[s] = 1.0 - image[s]
                        image[s] = np.power(image[s], gamma_c) * (v_max - v_min) + v_min

            if random.random() > 0.7:
                factor = np.random.uniform(0.9, 1.1)
                for s in range(n_slices):
                    mean = image[s].mean()
                    minm, maxm = image[s].min(), image[s].max()
                    image[s] = (image[s] - mean) * factor + mean
                    image[s] = np.clip(image[s], minm, maxm)

            if random.random() > 0.7:
                for s in range(n_slices):
                    sl = image[s]
                    if not np.all(np.isfinite(sl)):
                        continue
                    rng = float(sl.max()) - float(sl.min())
                    if rng < 1e-6:
                        continue
                    try:
                        from skimage.exposure import equalize_hist

                        image[s] = equalize_hist(sl)
                    except ValueError:
                        continue

            if random.random() > 0.7:
                for s in range(n_slices):
                    sl = image[s]
                    if not np.all(np.isfinite(sl)):
                        continue
                    rng = float(sl.max()) - float(sl.min())
                    if rng < 1e-6:
                        continue
                    try:
                        image[s] = random_sharpening(sl)
                    except (ValueError, FloatingPointError):
                        continue

            if random.random() > 0.7:
                std = np.random.uniform(0, 1)
                for s in range(n_slices):
                    image[s] = gaussian_filter(image[s], std, order=0)

            if random.random() > 0.5:
                for s in range(n_slices):
                    noise = np.random.normal(0, 0.05, image[s].shape)
                    image[s] = image[s] + noise

        return image, label
