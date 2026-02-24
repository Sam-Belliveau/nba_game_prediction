"""Training script for the multi-task value heads.

Loads a frozen (or lightly regularized) base Transformer checkpoint
and trains the Win Probability and Player Points PMF heads on
historical game outcomes.

Usage:
    python train_heads.py --checkpoint ../checkpoints/base_model_final.pt
    python train_heads.py --checkpoint ../checkpoints/base_model_final.pt --epochs 20
"""

from __future__ import annotations

import argparse
import logging
import pathlib
import sys
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Add Phase 2 to path
TRANSFORMER_DIR = (
    pathlib.Path(__file__).resolve().parent.parent / "2-nba-game-transformer"
)
if str(TRANSFORMER_DIR) not in sys.path:
    sys.path.insert(0, str(TRANSFORMER_DIR))

from config import TransformerConfig, resolve_device
from dataset import NBAGameDataset
from model import CausalNBATransformer
from heads import WinProbabilityHead, PlayerPointsPMFHead

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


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
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--limit-games", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    logger.info("Using device: %s", device)

    # Load frozen base model
    base_model, config = load_base_model(pathlib.Path(args.checkpoint), device)

    # Create value heads
    win_head = WinProbabilityHead(d_model=config.d_model).to(device)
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

    bce_loss_fn = nn.BCELoss()
    ce_loss_fn = nn.CrossEntropyLoss()

    checkpoint_dir = config.resolved_checkpoint_dir
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        win_head.train()
        points_head.train()
        epoch_win_loss = 0.0
        epoch_points_loss = 0.0
        num_batches = 0

        for batch in dataloader:
            game_clock = batch["game_clock"].to(device)
            action_ids = batch["action_ids"].to(device)
            player_ids = batch["player_ids"].to(device)
            score_diff = batch["score_diff"].to(device)
            padding_mask = batch["padding_mask"].to(device)

            with torch.no_grad():
                _, hidden_states = base_model(
                    game_clock=game_clock,
                    action_ids=action_ids,
                    player_ids=player_ids,
                    score_diff=score_diff,
                    padding_mask=padding_mask,
                )

            # Use the last non-padded hidden state for each sequence
            seq_lengths = (~padding_mask).sum(dim=1) - 1
            seq_lengths = seq_lengths.clamp(min=0)
            last_hidden = hidden_states[
                torch.arange(hidden_states.size(0), device=device),
                seq_lengths,
            ]

            # Win probability: target is 1 if home team wins (score_diff > 0 at end)
            final_score_diff = score_diff[
                torch.arange(score_diff.size(0), device=device),
                seq_lengths,
            ]
            win_target = (final_score_diff > 0).float().unsqueeze(1)
            win_pred = win_head(last_hidden)
            win_loss = bce_loss_fn(win_pred, win_target)

            # Player points PMF: simplified — use last score as pseudo-target
            # In production, this would use actual player stat lookups
            points_target = final_score_diff.abs().long().clamp(0, 99)
            points_pmf = points_head(last_hidden)
            points_logits = torch.log(points_pmf + 1e-8)
            points_loss = ce_loss_fn(points_logits, points_target)

            total_loss = win_loss + points_loss
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            epoch_win_loss += win_loss.item()
            epoch_points_loss += points_loss.item()
            num_batches += 1

        avg_win = epoch_win_loss / max(num_batches, 1)
        avg_pts = epoch_points_loss / max(num_batches, 1)
        logger.info(
            "Epoch %d/%d | Win Loss: %.4f | Points Loss: %.4f",
            epoch,
            args.epochs,
            avg_win,
            avg_pts,
        )

    # Save heads checkpoint
    heads_path = checkpoint_dir / "value_heads.pt"
    torch.save(
        {
            "win_head_state_dict": win_head.state_dict(),
            "points_head_state_dict": points_head.state_dict(),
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
