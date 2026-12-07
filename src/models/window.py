"""Sliding-window wrapper (tuning after Step 5, idea 3).

Training uses short random pieces of each ECG (e.g. 2.5 s, cut in src/augment.py).
To predict a full 10 s ECG, the wrapper cuts it into overlapping windows of the same
length, runs the model on every window, and averages the answers (the logits).

Why: every training ECG gives a different piece each epoch (more variety), and at
prediction time every part of the 10 s gets its own vote. This is the standard trick
behind the strongest published PTB-XL results (Strodthoff et al., 2020).
"""

import torch
import torch.nn as nn


class SlidingWindow(nn.Module):
    def __init__(self, model, window=250, stride=125):
        super().__init__()
        self.model = model
        self.window = window  # steps per window (250 = 2.5 s at 100 Hz)
        self.stride = stride  # steps between window starts (125 = half a window overlap)

    def forward(self, x):
        """x: (batch, 12, time) -> (batch, 5) logits."""
        if x.shape[-1] == self.window:  # already a training crop
            return self.model(x)
        # Full ECG: windows start at 0, 125, ..., 750 -> 7 windows for 1000 steps.
        starts = range(0, x.shape[-1] - self.window + 1, self.stride)
        windows = torch.cat([x[..., s:s + self.window] for s in starts])  # (n_windows * batch, 12, window)
        logits = self.model(windows).reshape(len(starts), x.shape[0], -1)
        return logits.mean(dim=0)  # average over the windows
