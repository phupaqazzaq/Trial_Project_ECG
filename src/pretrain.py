"""Tuning idea 4: self-supervised pre-training of the patch Transformer (masked patches).

Why: Transformers need a lot of data, and 17,084 labelled ECGs is not much. Pre-training
first teaches the model what normal ECG shapes look like, WITHOUT using any labels:
  1. cut each training ECG into its 20 patches (0.5 s each), as usual,
  2. hide 40 % of the patches (replace them with a learnable "mask" token),
  3. the Transformer must rebuild the hidden patches from the visible ones.
To do that it has to learn how heartbeats and leads fit together. Afterwards the normal
training script fine-tunes these weights on the 5 labels (config `pretrained:`).

Only the TRAINING folds (1-8) are used to learn. The validation fold's signals are
used only to watch the rebuild error (its labels are never read); the test fold is
not used at all.

Run with:  python -m src.pretrain --config configs/tune/pretrain_transformer.yaml
"""

import argparse
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
import yaml

from src.augment import augment_batch
from src.data import FIG_DIR, RESULTS_DIR
from src.dataset import get_dataloaders
from src.models import build_model
from src.train import lr_factor
from src.utils import get_device, set_seed


class MaskedPatchModel(nn.Module):
    """A PatchTransformer plus a mask token and a small 'rebuild' layer."""

    def __init__(self, transformer, mask_ratio):
        super().__init__()
        self.transformer = transformer
        self.mask_ratio = mask_ratio
        d_model = transformer.patch_embed.out_features
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        # Rebuild layer: from each output token back to the 600 raw values of its patch.
        self.rebuild = nn.Linear(d_model, transformer.patch_embed.in_features)

    def forward(self, x):
        """x: (batch, 12, 1000). Returns the mean squared rebuild error on the hidden patches."""
        t = self.transformer
        batch = x.shape[0]
        patches = x.transpose(1, 2).reshape(batch, t.n_patches, -1)  # (batch, 20, 600): the targets
        tokens = t.patch_embed(patches)                               # (batch, 20, d_model)

        # Pick which patches to hide, a different random set for every ECG.
        n_hide = round(self.mask_ratio * t.n_patches)                 # 40 % of 20 = 8 patches
        order = torch.rand(batch, t.n_patches, device=x.device).argsort(dim=1)
        hidden = torch.zeros(batch, t.n_patches, dtype=torch.bool, device=x.device)
        hidden.scatter_(1, order[:, :n_hide], True)
        # Hidden patches get the mask token instead of their content (the position stays,
        # because the encoder adds the positional embedding afterwards).
        tokens = torch.where(hidden[..., None], self.mask_token.expand(batch, t.n_patches, -1), tokens)

        out = t.encoder(tokens, return_tokens=True)[:, 1:]            # drop [CLS] -> (batch, 20, d_model)
        error = ((self.rebuild(out) - patches) ** 2).mean(dim=-1)     # (batch, 20): error per patch
        return error[hidden].mean()                                   # score only the hidden patches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    with open(args.config) as f:
        config = yaml.safe_load(f)

    set_seed(config["seed"])
    device = get_device()
    run_dir = os.path.join(RESULTS_DIR, config["run_name"])
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(config, f)

    loaders, _ = get_dataloaders(config["batch_size"], config["seed"])  # labels are ignored below
    model = MaskedPatchModel(build_model(config), config["mask_ratio"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda e: lr_factor(e, config["warmup_epochs"], config["epochs"], True))

    history = []
    start = time.time()
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        total = 0.0
        for x, _ in loaders["train"]:
            x = augment_batch(x.to(device), config.get("augment", {}))
            loss = model(x)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
            optimizer.step()
            total += loss.item() * len(x)
        scheduler.step()

        # Rebuild error on the validation signals (fixed random masks, so epochs compare fairly).
        model.eval()
        val_total = 0.0
        torch.manual_seed(0)
        with torch.no_grad():
            for x, _ in loaders["val"]:
                val_total += model(x.to(device)).item() * len(x)
        torch.manual_seed(config["seed"] + epoch)  # back to a training random stream
        history.append({"epoch": epoch, "train_error": total / len(loaders["train"].dataset),
                        "val_error": val_total / len(loaders["val"].dataset)})
        print(f"epoch {epoch:3d}  train rebuild error {history[-1]['train_error']:.4f}  "
              f"val rebuild error {history[-1]['val_error']:.4f}")

    # Save only the Transformer's own weights (not the mask token or rebuild layer, and
    # not the untrained classification head): this is what fine-tuning starts from.
    state = {k: v for k, v in model.transformer.state_dict().items() if not k.startswith("head.")}
    torch.save(state, os.path.join(run_dir, "pretrained.pt"))
    history = pd.DataFrame(history)
    history.to_csv(os.path.join(run_dir, "history.csv"), index=False)
    print(f"Pre-training took {time.time() - start:.0f}s. Saved {run_dir}/pretrained.pt")

    # Error 1.0 = no better than guessing 0 (the average of standardized signals).
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(history["epoch"], history["train_error"], label="train")
    ax.plot(history["epoch"], history["val_error"], label="val")
    ax.axhline(1.0, color="gray", linestyle="--", label="guess 0 (no learning)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Rebuild error of hidden patches (MSE)")
    ax.set_title("Masked-patch pre-training")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"pretraining_{config['run_name']}.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
