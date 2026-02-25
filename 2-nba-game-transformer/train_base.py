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
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import TransformerConfig
from dataset import NBAGameDataset
from fourier_features import KaiserFourierEmbedding, ContinuousFourierEncoder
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

# Continuous heads: (pred_key, target_key, encoder_method, importance_weight)
# Higher weight = more important feature
CONTINUOUS_HEADS = [
    ("pred_game_clock", "target_game_clock", "game_clock", 0.5),
    ("pred_score_diff", "target_score_diff", "score_diff", 1.0),
    ("pred_points_total", "target_points_total", "points_total", 1.0),
    ("pred_shot_distance", "target_shot_distance", "shot_distance", 0.3),
    ("pred_x_legacy", "target_x_legacy", "x_legacy", 0.3),
    ("pred_y_legacy", "target_y_legacy", "y_legacy", 0.3),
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
    fourier_encoder: ContinuousFourierEncoder,
    time_encoder: KaiserFourierEmbedding,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute the weighted multi-task loss.

    Categorical heads use cross-entropy.
    Continuous heads use cosine similarity against target Fourier embeddings.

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

    # --- Continuous losses (cosine similarity in Fourier embedding space) ---
    padding_mask = batch["padding_mask"].to(device)  # (B, T)
    active_mask = ~padding_mask  # True where NOT padded

    for pred_key, target_key, encoder_name, weight in CONTINUOUS_HEADS:
        target_raw = batch[target_key].to(device)  # (B, T)
        pred_emb = outputs[pred_key]  # (B, T, d_fourier_feature)

        # Compute target Fourier embedding (detached — no gradient through target)
        with torch.no_grad():
            if encoder_name == "game_clock":
                target_emb = time_encoder(target_raw)
            else:
                target_emb = fourier_encoder.encode_single(target_raw, encoder_name)

        if active_mask.any():
            # Flatten active positions: (N, D)
            pred_active = pred_emb[active_mask]
            target_active = target_emb[active_mask]

            # Cosine similarity loss: 1 - cos_sim (so 0 = perfect match)
            cos_sim = F.cosine_similarity(pred_active, target_active, dim=-1)
            cos_loss = (1.0 - cos_sim).mean()
        else:
            cos_loss = torch.tensor(0.0, device=device)

        total_loss = total_loss + weight * cos_loss
        name = target_key.replace("target_", "cos_")
        loss_dict[name] = cos_loss.item()

    loss_dict["total"] = total_loss.item()
    return total_loss, loss_dict


def train_one_epoch(
    model: CausalNBATransformer,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
    epoch: int,
    fourier_encoder: ContinuousFourierEncoder,
    time_encoder: KaiserFourierEmbedding,
) -> float:
    model.train()
    total_loss = 0.0
    num_batches = 0

    for batch_idx, batch in enumerate(dataloader):
        # Move inputs to device
        inputs = {k: batch[k].to(device) for k in INPUT_KEYS}

        optimizer.zero_grad()
        outputs = model(**inputs)

        loss, loss_dict = compute_multi_task_loss(
            outputs, batch, device, fourier_encoder, time_encoder
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss_dict["total"]
        num_batches += 1

        if (batch_idx + 1) % 10 == 0:
            ce_action = loss_dict.get("ce_action", 0)
            ce_sub = loss_dict.get("ce_sub_type", 0)
            cos_score = loss_dict.get("cos_score_diff", 0)
            logger.info(
                "Epoch %d | Batch %d | Total: %.4f | CE_act: %.4f | CE_sub: %.4f | Cos_score: %.4f | LR: %.2e",
                epoch,
                batch_idx + 1,
                loss_dict["total"],
                ce_action,
                ce_sub,
                cos_score,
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

    # Fourier encoders for target embedding computation (shared with model)
    fourier_encoder = model.continuous_fourier
    time_encoder = model.fourier_embedding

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
            model,
            dataloader,
            optimizer,
            scheduler,
            device,
            epoch,
            fourier_encoder,
            time_encoder,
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
