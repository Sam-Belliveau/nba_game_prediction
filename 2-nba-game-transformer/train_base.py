"""Training script for self-supervised next-token pretraining (multi-head).

Usage:
    python train_base.py
    python train_base.py --epochs 5 --limit-games 50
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

from config import TransformerConfig
from dataset import NBAGameDataset
from model import CausalNBATransformer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# Categorical heads: (logit_key, target_key, ignore_index)
CATEGORICAL_HEADS = [
    ("logits_action", "target_actions", 31),
    ("logits_sub_type", "target_sub_types", 65),
    ("logits_player", "target_players", 0),
    ("logits_team", "target_teams", 0),
    ("logits_period", "target_periods", 0),
    ("logits_shot_result", "target_shot_results", 3),
    ("logits_location", "target_locations", 3),
    ("logits_is_field_goal", "target_is_field_goals", 2),
    ("logits_shot_value", "target_shot_values", 4),
]

# Continuous targets: ordered to match model output columns
CONTINUOUS_TARGETS = [
    "target_game_clock",
    "target_score_diff",
    "target_x_legacy",
    "target_y_legacy",
    "target_shot_distance",
    "target_points_total",
]

# Input keys needed from the batch (everything except targets and padding_mask)
INPUT_KEYS = [
    "game_clock",
    "action_ids",
    "player_ids",
    "score_diff",
    "period_ids",
    "sub_type_ids",
    "team_ids",
    "shot_result_ids",
    "is_field_goal_ids",
    "shot_value_ids",
    "x_legacy",
    "y_legacy",
    "shot_distance",
    "points_total",
    "location_ids",
    "padding_mask",
]


def compute_multi_task_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute the weighted multi-task loss.

    Returns:
        total_loss: scalar tensor for backpropagation
        loss_dict: per-head losses for logging
    """
    loss_dict: dict[str, float] = {}
    total_loss = torch.tensor(0.0, device=device)

    # --- Categorical losses (cross-entropy) ---
    for logit_key, target_key, ignore_idx in CATEGORICAL_HEADS:
        logits = outputs[logit_key]  # (B, T, C)
        targets = batch[target_key].to(device)  # (B, T)
        num_classes = logits.size(-1)
        # Hash targets to match compact embedding tables (team/player)
        if target_key in ("target_teams", "target_players"):
            targets = targets % num_classes
        flat_targets = targets.reshape(-1)
        # Guard: if ALL targets are ignore_index, CE returns NaN — skip
        has_valid = (flat_targets != ignore_idx).any().item()
        if has_valid:
            ce_loss = nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                flat_targets,
                ignore_index=ignore_idx,
            )
            total_loss = total_loss + ce_loss
            loss_dict[logit_key.replace("logits_", "ce_")] = ce_loss.item()
        else:
            loss_dict[logit_key.replace("logits_", "ce_")] = 0.0

    # --- Continuous losses (MSE) ---
    pred_continuous = outputs["pred_continuous"]  # (B, T, 6)
    padding_mask = batch["padding_mask"].to(device)  # (B, T)
    active_mask = ~padding_mask  # True where NOT padded

    for i, target_key in enumerate(CONTINUOUS_TARGETS):
        target = batch[target_key].to(device)  # (B, T)
        pred = pred_continuous[:, :, i]  # (B, T)

        # Normalize to ~[0,1] scale to prevent gradient explosion
        _NORM = {
            "target_game_clock": 2880.0,
            "target_score_diff": 50.0,
            "target_x_legacy": 250.0,
            "target_y_legacy": 500.0,
            "target_shot_distance": 50.0,
            "target_points_total": 50.0,
        }
        norm = _NORM.get(target_key, 1.0)

        # Mask out padded positions
        if active_mask.any():
            mse_loss = nn.functional.mse_loss(
                pred[active_mask] / norm, target[active_mask] / norm
            )
        else:
            mse_loss = torch.tensor(0.0, device=device)

        # Scale down continuous losses relative to categorical ones
        total_loss = total_loss + 0.1 * mse_loss
        name = target_key.replace("target_", "mse_")
        loss_dict[name] = mse_loss.item()

    loss_dict["total"] = total_loss.item()
    return total_loss, loss_dict


def train_one_epoch(
    model: CausalNBATransformer,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
    epoch: int,
) -> float:
    model.train()
    total_loss = 0.0
    num_batches = 0

    for batch_idx, batch in enumerate(dataloader):
        # Move inputs to device
        inputs = {k: batch[k].to(device) for k in INPUT_KEYS}

        optimizer.zero_grad()
        outputs = model(**inputs)

        loss, loss_dict = compute_multi_task_loss(outputs, batch, device)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss_dict["total"]
        num_batches += 1

        if (batch_idx + 1) % 10 == 0:
            ce_action = loss_dict.get("ce_action", 0)
            ce_sub = loss_dict.get("ce_sub_type", 0)
            logger.info(
                "Epoch %d | Batch %d | Total: %.4f | CE_act: %.4f | CE_sub: %.4f | LR: %.2e",
                epoch,
                batch_idx + 1,
                loss_dict["total"],
                ce_action,
                ce_sub,
                scheduler.get_last_lr()[0],
            )

    return total_loss / max(num_batches, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train base NBA Transformer")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--limit-games", type=int, default=None)
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()

    config = TransformerConfig.from_yaml(
        pathlib.Path(args.config) if args.config else None
    )

    if args.epochs is not None:
        config = TransformerConfig(
            **{
                **{
                    f.name: getattr(config, f.name)
                    for f in config.__dataclass_fields__.values()
                },
                "epochs": args.epochs,
            }
        )

    device = config.device
    logger.info("Using device: %s", device)

    # Dataset
    dataset = NBAGameDataset(
        db_path=config.resolved_cache_db_path,
        max_sequence_length=config.max_sequence_length,
        limit_games=args.limit_games,
    )
    logger.info("Dataset: %d games", len(dataset))

    if len(dataset) == 0:
        logger.error(
            "No games found in %s — run Phase 1 fetch_season.py first",
            config.resolved_cache_db_path,
        )
        sys.exit(1)

    dataloader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=True,
    )

    # Model
    model = CausalNBATransformer(config).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info("Model parameters: %s", f"{total_params:,}")

    # Optimizer + Scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    total_steps = config.epochs * len(dataloader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(total_steps, 1),
    )

    # Training loop
    config.resolved_checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, config.epochs + 1):
        epoch_start = time.monotonic()
        avg_loss = train_one_epoch(
            model, dataloader, optimizer, scheduler, device, epoch
        )
        epoch_time = time.monotonic() - epoch_start

        logger.info(
            "Epoch %d/%d | Avg Loss: %.4f | Time: %.1fs",
            epoch,
            config.epochs,
            avg_loss,
            epoch_time,
        )

        # Save checkpoint
        checkpoint_path = (
            config.resolved_checkpoint_dir / f"base_model_epoch_{epoch}.pt"
        )
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "loss": avg_loss,
                "config": config,
            },
            checkpoint_path,
        )
        logger.info("Saved checkpoint: %s", checkpoint_path)

    # Save final model
    final_path = config.resolved_checkpoint_dir / "base_model_final.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config,
        },
        final_path,
    )
    logger.info("Training complete. Final model: %s", final_path)


if __name__ == "__main__":
    main()
