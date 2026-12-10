"""Image degradations shared by training (robust augmentation) and testing.

All degradations act on the padded, resized uint8 photo (model input size) before normalisation.
  blur_s{sigma}              Gaussian blur, standard deviation sigma pixels (scaled with the input size)
  down_x{f}                  bilinear downsampling by factor f, then bilinear upsampling back
  blur_s{sigma}+down_x{f}    blur first, then downsampling
"""
import numpy as np
from PIL import Image, ImageFilter

from common import AUG_PROB, BLUR_SIGMA, DOWN_FACTOR


def parse(condition):
    """'blur_s2' -> ('blur', 2.0); 'clean' -> ('clean', 0.0)."""
    if condition == 'clean':
        return 'clean', 0.0
    kind, value = condition.split('_', 1)
    return kind, float(value[1:])


def _scale(pixels):
    return pixels.shape[0] / 384.0


def apply(pixels, kind, value):
    """Return a degraded copy of an HxWx3 uint8 photo."""
    if kind == 'clean':
        return pixels
    if kind == 'blur':
        image = Image.fromarray(pixels).filter(ImageFilter.GaussianBlur(radius=float(value) * _scale(pixels)))
        return np.asarray(image, dtype=np.uint8)
    if kind == 'down':
        image = Image.fromarray(pixels)
        size = image.size[0]
        small = max(1, round(size / float(value)))
        image = image.resize((small, small), Image.Resampling.BILINEAR).resize((size, size), Image.Resampling.BILINEAR)
        return np.asarray(image, dtype=np.uint8)
    raise ValueError(f'Unknown degradation {kind}')


def apply_condition(pixels, condition):
    for part in condition.split('+'):
        pixels = apply(pixels, *parse(part))
    return pixels


def sample_spec(rng, family, force=False):
    """Random training degradation. family: 'both'. force=True always degrades."""
    if not force and rng.random() >= AUG_PROB:
        return 'clean', 0.0
    kind = family if family in ('blur', 'down') else ('blur' if rng.random() < 0.5 else 'down')
    low, high = BLUR_SIGMA if kind == 'blur' else DOWN_FACTOR
    return kind, float(rng.uniform(low, high))
