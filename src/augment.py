"""Plan Step 2: simple data augmentation for TRAINING batches only.

Augmentation shows the model a slightly different version of each ECG every epoch,
so it cannot simply memorize the 17,084 training ECGs (= less overfitting).
Validation and test ECGs are never augmented.

Each change is switched on by a value in the config's `augment` section:
  scale:     multiply each ECG by a random factor in [1 - scale, 1 + scale]
  noise_std: add Gaussian noise (in standardized units, the signal's std is 1)
  max_shift: shift each ECG in time by up to this many steps (100 steps = 1 s)
  crop:      keep one random piece of this many steps (added after Step 5, see below)
"""

import torch


def augment_batch(x, augment):
    """x: (batch, 12 leads, 1000 steps), already on the GPU. Returns a changed copy."""
    batch = x.shape[0]

    if augment.get("scale", 0) > 0:
        # One factor per ECG, the same for all 12 leads, so the ratio between leads stays real.
        s = augment["scale"]
        factor = 1 + (torch.rand(batch, 1, 1, device=x.device) * 2 - 1) * s
        x = x * factor

    if augment.get("noise_std", 0) > 0:
        x = x + torch.randn_like(x) * augment["noise_std"]

    if augment.get("max_shift", 0) > 0:
        # Circular shift: the part pushed off one end comes back at the other end.
        # ECGs repeat every heartbeat, so this mostly moves where the beats fall in time.
        m = augment["max_shift"]
        shifts = torch.randint(-m, m + 1, (batch,)).tolist()
        x = torch.stack([torch.roll(x[i], shifts[i], dims=-1) for i in range(batch)])

    if augment.get("crop", 0) > 0:
        # Random crop (tuning idea 3): keep one random piece of `crop` steps per ECG,
        # e.g. 250 steps = 2.5 s. Used together with the sliding-window wrapper
        # (src/models/window.py), which averages over windows of the same length.
        n = augment["crop"]
        starts = torch.randint(0, x.shape[-1] - n + 1, (batch,)).tolist()
        x = torch.stack([x[i, :, s:s + n] for i, s in enumerate(starts)])

    return x
