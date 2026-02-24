"""Training script for self-supervised next-token pretraining.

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


def train_one_epoch(
    model: CausalNBATransformer,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
) -> float:
    model.train()
    total_loss = 0.0
    num_batches = 0

    for batch_idx, batch in enumerate(dataloader):
        game_clock = batch["game_clock"].to(device)
        action_ids = batch["action_ids"].to(device)
        player_ids = batch["player_ids"].to(device)
        score_diff = batch["score_diff"].to(device)
        targets = batch["target_actions"].to(device)
        padding_mask = batch["padding_mask"].to(device)

        optimizer.zero_grad()

        logits, _ = model(
            game_clock=game_clock,
            action_ids=action_ids,
            player_ids=player_ids,
            score_diff=score_diff,
            padding_mask=padding_mask,
        )

        # Flatten for cross-entropy: (B*T, C) vs (B*T,)
        loss = criterion(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        num_batches += 1

        if (batch_idx + 1) % 10 == 0:
            logger.info(
                "Epoch %d | Batch %d | Loss: %.4f | LR: %.2e",
                epoch,
                batch_idx + 1,
                loss.item(),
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

    # Loss (ignore padding token)
    criterion = nn.CrossEntropyLoss(ignore_index=31)

    # Training loop
    config.resolved_checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, config.epochs + 1):
        epoch_start = time.monotonic()
        avg_loss = train_one_epoch(
            model, dataloader, optimizer, scheduler, criterion, device, epoch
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
