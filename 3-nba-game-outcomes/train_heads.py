"""Training script for the multi-task value heads.

Loads a frozen base Transformer checkpoint and trains:
  - SliceAwareWinProbabilityHead (exploits structured token slices)
  - PlayerPointsPMFHead (softmax over point bins)

Uses cosine annealing LR scheduler and saves full config in checkpoint.

Usage:
    python train_heads.py                          # auto-finds latest checkpoint
    python train_heads.py --checkpoint path/to.pt  # explicit checkpoint
    python train_heads.py --epochs 20
"""

from __future__ import annotations

import argparse
import logging
import pathlib
import re
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Add Phase 2 to path
TRANSFORMER_DIR = (
    pathlib.Path(__file__).resolve().parent.parent / "2-nba-game-transformer"
)
if str(TRANSFORMER_DIR) not in sys.path:
    sys.path.insert(0, str(TRANSFORMER_DIR))

from config import TransformerConfig, resolve_device, PROJECT_ROOT
from dataset import NBAGameDataset
from model import CausalNBATransformer
from heads import SliceAwareWinProbabilityHead, PlayerPointsPMFHead

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# Input keys needed by the base model
INPUT_KEYS = [
    "game_clock",
    "action_ids",
    "player_ids",
    "score_diff",
    "period_ids",
    "sub_type_ids",
    "team_ids",
    "x_legacy",
    "y_legacy",
    "points_total",
    "padding_mask",
]


def find_latest_checkpoint(checkpoint_dir: pathlib.Path) -> pathlib.Path | None:
    """Scan checkpoint_dir for base_model_epoch_*.pt and return the latest."""
    best_epoch = -1
    best_path: pathlib.Path | None = None
    pattern = re.compile(r"base_model_epoch_(\d+)\.pt$")
    for p in checkpoint_dir.glob("base_model_epoch_*.pt"):
        m = pattern.search(p.name)
        if m:
            epoch = int(m.group(1))
            if epoch > best_epoch:
                best_epoch = epoch
                best_path = p
    return best_path


def resolve_checkpoint(explicit_path: str | None) -> pathlib.Path:
    """Return an explicit checkpoint path, or auto-discover the latest one."""
    if explicit_path is not None:
        p = pathlib.Path(explicit_path)
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        return p

    # Auto-discover from default checkpoint dir
    config = TransformerConfig.from_yaml()
    checkpoint_dir = config.resolved_checkpoint_dir
    latest = find_latest_checkpoint(checkpoint_dir)
    if latest is not None:
        return latest

    # Fall back to base_model_final.pt
    final = checkpoint_dir / "base_model_final.pt"
    if final.exists():
        return final

    raise FileNotFoundError(
        f"No checkpoints found in {checkpoint_dir}. "
        "Train the base model first or pass --checkpoint explicitly."
    )


def load_base_model(
    checkpoint_path: pathlib.Path,
    device: torch.device,
) -> tuple[CausalNBATransformer, TransformerConfig]:
    """Load the pretrained base model and freeze its parameters."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint["config"]

    model = CausalNBATransformer(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    for param in model.parameters():
        param.requires_grad = False

    model.eval()
    return model, config


def main() -> None:
    parser = argparse.ArgumentParser(description="Train value heads")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to base model checkpoint (auto-discovers latest if omitted)",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--limit-games", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    logger.info("Using device: %s", device)

    # Resolve checkpoint (auto-discover latest if not specified)
    checkpoint_path = resolve_checkpoint(args.checkpoint)
    logger.info("Using checkpoint: %s", checkpoint_path)

    # Load frozen base model
    base_model, config = load_base_model(checkpoint_path, device)
    logger.info("d_model: %d", config.d_model)

    # Create value heads — slice-aware win head exploits structured tokens
    win_head = SliceAwareWinProbabilityHead(
        d_model=config.d_model,
        slice_score_diff=base_model.slice_score_diff,
        slice_points_total=base_model.slice_points_total,
        hidden_dim=128,
        dropout=config.dropout,
    ).to(device)
    points_head = PlayerPointsPMFHead(
        d_model=config.d_model,
        num_bins=100,
    ).to(device)

    # Dataset
    dataset = NBAGameDataset(
        db_path=config.resolved_cache_db_path,
        max_sequence_length=config.max_sequence_length,
        limit_games=args.limit_games,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=True,
    )

    logger.info("Dataset: %d games", len(dataset))

    # Optimizer for head parameters only
    head_params = list(win_head.parameters()) + list(points_head.parameters())
    optimizer = torch.optim.AdamW(head_params, lr=args.lr, weight_decay=0.01)

    # Cosine annealing scheduler
    total_steps = args.epochs * len(dataloader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(total_steps, 1),
    )

    bce_loss_fn = nn.BCELoss()

    checkpoint_dir = config.resolved_checkpoint_dir
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        win_head.train()
        points_head.train()
        epoch_win_loss = 0.0
        epoch_points_loss = 0.0
        num_batches = 0
        epoch_start = time.monotonic()

        for batch in dataloader:
            inputs = {k: batch[k].to(device) for k in INPUT_KEYS}

            with torch.no_grad():
                outputs = base_model(**inputs)
                hidden_states = outputs["hidden_states"]  # (B, T, d_model)

            padding_mask = inputs["padding_mask"]

            # ---- Win probability via attention-pooled, slice-aware head ----
            win_pred = win_head(hidden_states, padding_mask=padding_mask)

            # Target: 1 if home team wins (final score_diff > 0)
            score_diff = inputs["score_diff"]
            seq_lengths = (~padding_mask).sum(dim=1) - 1
            seq_lengths = seq_lengths.clamp(min=0)
            final_score_diff = score_diff[
                torch.arange(score_diff.size(0), device=device),
                seq_lengths,
            ]
            win_target = (final_score_diff > 0).float().unsqueeze(1)
            win_loss = bce_loss_fn(win_pred, win_target)

            # ---- Player points PMF: use last hidden state ----
            last_hidden = hidden_states[
                torch.arange(hidden_states.size(0), device=device),
                seq_lengths,
            ]
            # Note: using abs(score_diff) as a proxy target. In production,
            # replace with actual player point lookups from the dataset.
            points_target = final_score_diff.abs().long().clamp(0, 99)
            points_logits = points_head(last_hidden)  # raw logits
            points_loss = F.cross_entropy(points_logits, points_target)

            total_loss = win_loss + points_loss
            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(head_params, max_norm=1.0)
            optimizer.step()
            scheduler.step()

            epoch_win_loss += win_loss.item()
            epoch_points_loss += points_loss.item()
            num_batches += 1

        avg_win = epoch_win_loss / max(num_batches, 1)
        avg_pts = epoch_points_loss / max(num_batches, 1)
        lr = scheduler.get_last_lr()[0]
        epoch_time = time.monotonic() - epoch_start
        logger.info(
            "Epoch %d/%d | Win: %.4f | Pts: %.4f | LR: %.1e | %.1fs",
            epoch,
            args.epochs,
            avg_win,
            avg_pts,
            lr,
            epoch_time,
        )

    # Save heads checkpoint (includes full config for reproducibility)
    heads_path = checkpoint_dir / "value_heads.pt"
    torch.save(
        {
            "win_head_state_dict": win_head.state_dict(),
            "points_head_state_dict": points_head.state_dict(),
            "config": config,
            "slice_score_diff": base_model.slice_score_diff,
            "slice_points_total": base_model.slice_points_total,
            "d_model": config.d_model,
            "win_hidden_dim": 128,
            "points_hidden_dim": 256,
            "num_bins": 100,
        },
        heads_path,
    )
    logger.info("Saved value heads: %s", heads_path)


if __name__ == "__main__":
    main()
