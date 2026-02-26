"""Training script for self-supervised next-token pretraining (concatenated tokens).

Architecture:
  - Tokens are concatenated embeddings from 6 streams
  - Per-stream MLP heads predict sinusoidal streams (cosine sim loss)
  - Full-context readout heads predict categorical/embedding streams (cross-entropy loss)
  - Auxiliary heads predict game-state targets (next_scorer, score_delta)

Optimized for throughput:
  - Dataset preloaded into memory (no per-sample I/O)
  - set_to_none=True for zero_grad, non_blocking .to() transfers
  - Deferred .item() calls (only on log steps)

Usage:
    python train_base.py
    python train_base.py --epochs 5 --limit-games 50
"""

from __future__ import annotations

import argparse
import logging
import math
import pathlib
import re
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split

from config import TransformerConfig
from dataset import NBAGameDataset
from model import CausalNBATransformer
from training_gui import TrainingGUI

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# Input keys needed from the batch (everything except targets and padding_mask)
INPUT_KEYS = [
    "game_clock",
    "action_ids",
    "player_ids",
    "points_diff",
    "team_ids",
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


def prune_old_checkpoints(
    checkpoint_dir: pathlib.Path, current_epoch: int, keep: int = 10
) -> None:
    """Delete base_model_epoch_*.pt files older than `keep` epochs."""
    pattern = re.compile(r"base_model_epoch_(\d+)\.pt$")
    cutoff = current_epoch - keep
    for p in checkpoint_dir.glob("base_model_epoch_*.pt"):
        m = pattern.search(p.name)
        if m and int(m.group(1)) < cutoff:
            p.unlink()
            logger.info("Pruned old checkpoint: %s", p.name)


def _build_optimizer(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    """Build AdamW with proper weight-decay parameter groups.

    Weight decay is only applied to parameters with ndim >= 2 (weight
    matrices).  Biases, LayerNorm scale/shift, and 1-D parameters are
    exempt — decaying them hurts convergence and is mathematically
    unsound (they have no L2-regularisation interpretation).
    """
    decay_params = []
    no_decay_params = []
    for param in model.parameters():
        if not param.requires_grad:
            continue
        if param.ndim >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    n_decay = sum(p.numel() for p in decay_params)
    n_no_decay = sum(p.numel() for p in no_decay_params)
    logger.info(
        "Optimizer groups: %d decay params (%s), %d no-decay params (%s)",
        len(decay_params),
        f"{n_decay:,}",
        len(no_decay_params),
        f"{n_no_decay:,}",
    )

    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
    )


def migrate_model_weights(
    model: CausalNBATransformer,
    old_state_dict: dict[str, torch.Tensor],
) -> list[str]:
    """Load old_state_dict into model, expanding any resized embedding layers.

    Keys that exist in both dicts with matching shapes are loaded directly.
    Keys with shape mismatches (e.g. vocab-size growth) are partially copied
    — the old weights fill a slice of the new (larger) tensor.
    Keys only in old_state_dict are skipped; keys only in the new model
    keep their random initialisation.

    Returns:
        List of key names that were resized (empty if perfect match).
    """
    model_state = model.state_dict()
    compatible: dict[str, torch.Tensor] = {}
    resized: list[str] = []

    for k, v in old_state_dict.items():
        if k in model_state and v.shape != model_state[k].shape:
            resized.append(k)
        elif k in model_state:
            compatible[k] = v
        else:
            logger.info("Skipping checkpoint key (not in model): %s", k)

    model.load_state_dict(compatible, strict=False)

    for k in resized:
        old_t = old_state_dict[k]
        slices = tuple(slice(0, s) for s in old_t.shape)
        model_state[k][slices] = old_t
        logger.info(
            "Expanded %s: %s → %s",
            k,
            list(old_t.shape),
            list(model_state[k].shape),
        )

    return resized


TASK_NAMES = [
    "cos_clock",
    "ce_pts_diff",
    "ce_pts",
    "ce_action",
    "ce_player",
    "ce_team",
    "aux_next_scorer",
    "aux_score_delta",
    "aux_final_margin",
]


def compute_multi_task_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    model: CausalNBATransformer,
    device: torch.device,
    loss_ema: dict[str, float],
    ema_decay: float,
    loss_weights: dict[str, float],
    log_this_step: bool = False,
) -> tuple[torch.Tensor, dict[str, float] | None]:
    """Compute the weighted, RMS-normalised multi-task loss.

    Normalisation uses RMS (root-mean-square) EMA:
        EMA(loss²) → sqrt → scale
    This is simpler and more stable than exp-space, handles large
    losses without overflow, and naturally provides a scale that
    tracks the magnitude of each task's loss.

    Each task is then weighted by its config-specified importance weight.

    Returns:
        total_loss: scalar tensor for backpropagation
        loss_dict: per-head losses (only when log_this_step is True)
    """
    raw_losses: list[tuple[str, torch.Tensor]] = []
    loss_dict: dict[str, float] | None = {} if log_this_step else None

    padding_mask = batch["padding_mask"].to(device, non_blocking=True)
    active_mask = ~padding_mask

    # ---- Sinusoidal stream losses (cosine similarity via per-stream heads) ----
    # Only game_clock remains sinusoidal
    sinusoidal_streams = [
        ("cos_clock", "target_game_clock", "pred_time", model.time_encoding),
    ]

    has_active = active_mask.any()

    for name, target_key, pred_key, encoder in sinusoidal_streams:
        target_raw = batch[target_key].to(device, non_blocking=True)
        target_emb = encoder(target_raw)
        pred = outputs[pred_key]

        if has_active:
            cos_sim = F.cosine_similarity(
                pred[active_mask],
                target_emb[active_mask],
                dim=-1,
            )
            raw_loss = (1.0 - cos_sim).mean()
        else:
            raw_loss = torch.tensor(0.0, device=device)

        raw_losses.append((name, raw_loss))

    # ---- Categorical / embedding stream losses (cross-entropy) ----
    categorical_streams = [
        ("ce_pts_diff", "logits_points_diff", "target_points_diff", -1),
        ("ce_pts", "logits_points_total", "target_points_total", -1),
        ("ce_action", "logits_action", "target_actions", 31),
        ("ce_player", "logits_player", "target_players", 0),
        ("ce_team", "logits_team", "target_teams", 0),
    ]

    for name, logit_key, target_key, ignore_idx in categorical_streams:
        logits = outputs[logit_key]
        targets = batch[target_key].to(device, non_blocking=True)
        ce_loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            targets.reshape(-1),
            ignore_index=ignore_idx,
        )
        raw_losses.append((name, ce_loss))

    # ---- Auxiliary game-state losses ----
    # Next scorer: 3-class CE (home=0, away=1, neither=2)
    next_scorer_logits = outputs["logits_next_scorer"]
    next_scorer_targets = batch["target_next_scorer"].to(device, non_blocking=True)
    aux_ns_loss = F.cross_entropy(
        next_scorer_logits.view(-1, 3),
        next_scorer_targets.reshape(-1),
        ignore_index=255,
    )
    raw_losses.append(("aux_next_scorer", aux_ns_loss))

    # Score delta: Huber regression (MSE would produce huge initial losses
    # that poison the exp-space EMA — Huber transitions to linear for |e|>1)
    pred_delta = outputs["pred_score_delta"].squeeze(-1)  # (B, T)
    target_delta = batch["target_score_delta"].to(device, non_blocking=True)
    if has_active:
        aux_sd_loss = F.smooth_l1_loss(
            pred_delta[active_mask], target_delta[active_mask]
        )
    else:
        aux_sd_loss = torch.tensor(0.0, device=device)
    raw_losses.append(("aux_score_delta", aux_sd_loss))

    # Final margin: Huber regression of game's final score_diff
    pred_margin = outputs["pred_final_margin"].squeeze(-1)  # (B, T)
    target_margin = batch["target_final_margin"].to(device, non_blocking=True)
    if has_active:
        aux_fm_loss = F.smooth_l1_loss(
            pred_margin[active_mask], target_margin[active_mask]
        )
    else:
        aux_fm_loss = torch.tensor(0.0, device=device)
    raw_losses.append(("aux_final_margin", aux_fm_loss))

    # ---- RMS EMA normalise + weight and sum ----
    # On log steps we sync to CPU to update EMA and record metrics.
    # On non-log steps we skip .item() entirely (avoids GPU→CPU sync)
    # and use the stale EMA scale, which barely drifts at 0.99 decay.
    weighted_parts: list[torch.Tensor] = []

    if log_this_step:
        # Sync once: pull all raw losses to CPU in one go
        raw_vals = {name: raw.detach().item() for name, raw in raw_losses}

        for name, raw in raw_losses:
            val = raw_vals[name]
            sq_val = val * val

            # Update EMA of squared loss (seed on first step)
            if name not in loss_ema:
                if math.isfinite(sq_val):
                    loss_ema[name] = sq_val
            else:
                if math.isfinite(sq_val):
                    loss_ema[name] = (
                        ema_decay * loss_ema[name] + (1 - ema_decay) * sq_val
                    )

            # RMS scale = sqrt(EMA(loss²))
            ema_sq = loss_ema.get(name)
            if ema_sq is not None and ema_sq > 0:
                scale = math.sqrt(ema_sq)
            else:
                scale = max(abs(val), 1e-8)

            weight = loss_weights.get(name, 1.0)
            weighted_parts.append(weight * raw / scale)
            if loss_dict is not None:
                loss_dict[name] = val
    else:
        # Fast path: no .item(), no EMA update, use stale scales
        for name, raw in raw_losses:
            ema_sq = loss_ema.get(name)
            if ema_sq is not None and ema_sq > 0:
                scale = math.sqrt(ema_sq)
            else:
                # EMA not yet seeded — fall back to a single sync
                val = raw.detach().item()
                scale = max(abs(val), 1e-8)
                loss_ema[name] = val * val  # seed it

            weight = loss_weights.get(name, 1.0)
            weighted_parts.append(weight * raw / scale)

    total_loss = torch.stack(weighted_parts).sum()
    if loss_dict is not None:
        loss_dict["total"] = total_loss.item()

    return total_loss, loss_dict


def train_one_epoch(
    model: CausalNBATransformer,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
    epoch: int,
    loss_ema: dict[str, float],
    ema_decay: float,
    loss_weights: dict[str, float],
    log_interval: int,
    amp_dtype: torch.dtype = torch.bfloat16,
    scaler: torch.amp.GradScaler | None = None,
    gui: TrainingGUI | None = None,
) -> float:
    model.train()
    running_loss = torch.tensor(0.0, device=device)
    num_batches = 0

    use_amp = device.type != "cpu"
    total_batches = len(dataloader)

    for batch_idx, batch in enumerate(dataloader):
        inputs = {k: batch[k].to(device, non_blocking=True) for k in INPUT_KEYS}

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            outputs = model(**inputs)

            log_this_step = (batch_idx + 1) % log_interval == 0
            loss, loss_dict = compute_multi_task_loss(
                outputs,
                batch,
                model,
                device,
                loss_ema,
                ema_decay,
                loss_weights,
                log_this_step=log_this_step,
            )

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

        running_loss += loss.detach()
        num_batches += 1

        # Update progress bar every batch (lightweight, no GPU sync)
        if gui is not None:
            gui.on_progress(epoch, batch_idx + 1, total_batches)

        if log_this_step and loss_dict is not None:
            lr = scheduler.get_last_lr()[0]

            # Feed the GUI (if active, skip terminal logging)
            if gui is not None:
                gui.on_batch_end(
                    epoch,
                    batch_idx + 1,
                    total_batches,
                    loss_dict,
                    lr,
                    loss_ema=loss_ema,
                )
            else:
                logger.info(
                    "E%d B%d LR=%.1e | total=%.3f",
                    epoch,
                    batch_idx + 1,
                    lr,
                    loss_dict["total"],
                )
                cos = " | ".join(
                    f"{k}={v:.4f}" for k, v in loss_dict.items() if k.startswith("cos_")
                )
                ce = " | ".join(
                    f"{k}={v:.4f}" for k, v in loss_dict.items() if k.startswith("ce_")
                )
                aux = " | ".join(
                    f"{k}={v:.4f}" for k, v in loss_dict.items() if k.startswith("aux_")
                )

                def _rms_ema(k: str) -> str:
                    v = loss_ema.get(k)
                    return f"{k}={math.sqrt(v):.4f}" if v and v > 0 else f"{k}=n/a"

                ema_cos = " | ".join(
                    _rms_ema(k) for k in TASK_NAMES if k.startswith("cos_")
                )
                ema_ce = " | ".join(
                    _rms_ema(k) for k in TASK_NAMES if k.startswith("ce_")
                )
                ema_aux = " | ".join(
                    _rms_ema(k) for k in TASK_NAMES if k.startswith("aux_")
                )
                logger.info("     cos: %s", cos)
                logger.info(" ema cos: %s", ema_cos)
                logger.info("      ce: %s", ce)
                logger.info(" ema  ce: %s", ema_ce)
                logger.info("     aux: %s", aux)
                logger.info(" ema aux: %s", ema_aux)

    avg_loss = (running_loss / max(num_batches, 1)).item()
    return avg_loss


@torch.no_grad()
def evaluate(
    model: CausalNBATransformer,
    dataloader: DataLoader,
    device: torch.device,
    loss_ema: dict[str, float],
    ema_decay: float,
    loss_weights: dict[str, float],
    amp_dtype: torch.dtype = torch.bfloat16,
) -> float:
    """Run a no-grad forward pass over the validation set and return avg loss."""
    model.eval()
    running_loss = torch.tensor(0.0, device=device)
    num_batches = 0
    # Use a copy so validation doesn't mutate the training EMA
    val_ema = dict(loss_ema)

    use_amp = device.type != "cpu"

    for batch in dataloader:
        inputs = {k: batch[k].to(device, non_blocking=True) for k in INPUT_KEYS}

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            outputs = model(**inputs)
            loss, _ = compute_multi_task_loss(
                outputs,
                batch,
                model,
                device,
                val_ema,
                ema_decay,
                loss_weights,
                log_this_step=False,
            )
        running_loss += loss.detach()
        num_batches += 1

    model.train()
    return (running_loss / max(num_batches, 1)).item()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train base NBA Transformer")
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--limit-games",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Disable the live training GUI window",
    )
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
    logger.info("d_model (inferred): %d", config.d_model)

    # Dataset (preloads all games into memory)
    dataset = NBAGameDataset(
        db_path=config.resolved_cache_db_path,
        max_sequence_length=config.max_sequence_length,
        max_points_diff=config.max_points_diff,
        max_points_total=config.max_points_total,
        limit_games=args.limit_games,
    )
    logger.info(
        "Dataset: %d games, %d unique players, %d unique teams",
        len(dataset),
        dataset.num_players,
        dataset.num_teams,
    )
    logger.info(
        "Vocab capacity (padded): players %d → %d, teams %d → %d",
        dataset.num_players,
        config.padded_num_players,
        dataset.num_teams,
        config.padded_num_teams,
    )

    if len(dataset) == 0:
        logger.error(
            "No games found in %s — run Phase 1 fetch_season.py first",
            config.resolved_cache_db_path,
        )
        sys.exit(1)

    # Update config with actual player/team counts from vocab
    config = TransformerConfig(
        **{
            **{
                f.name: getattr(config, f.name)
                for f in config.__dataclass_fields__.values()
            },
            "num_players": dataset.num_players,
            "num_teams": dataset.num_teams,
        }
    )

    # Train / validation split (90/10)
    total = len(dataset)
    val_size = max(1, int(total * 0.1))
    train_size = total - val_size
    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )
    logger.info("Split: %d train / %d val games", train_size, val_size)

    # DataLoaders — data is fully in-memory so workers add serialization
    # overhead rather than I/O parallelism. pin_memory speeds CUDA transfers.
    use_pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=True,
        pin_memory=use_pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
        pin_memory=use_pin_memory,
    )

    # Model
    model = CausalNBATransformer(config)
    model = model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info("Model parameters: %s", f"{total_params:,}")

    # AMP dtype: Turing (SM 7.x) needs float16 + GradScaler; Ampere+ uses bfloat16
    if device.type == "cuda":
        major, _ = torch.cuda.get_device_capability(device)
        amp_dtype = torch.bfloat16 if major >= 8 else torch.float16
    else:
        amp_dtype = torch.bfloat16
    scaler = torch.amp.GradScaler(enabled=(amp_dtype == torch.float16))
    logger.info("AMP dtype: %s, GradScaler: %s", amp_dtype, scaler.is_enabled())

    # Optional torch.compile
    try:
        model = torch.compile(model)
        logger.info("torch.compile enabled")
    except Exception as e:
        logger.warning("torch.compile failed, running without: %s", e)

    # Optimizer + Scheduler
    optimizer = _build_optimizer(model, config.learning_rate, config.weight_decay)
    total_steps = config.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(total_steps, 1),
    )

    # Resume from latest checkpoint if available
    config.resolved_checkpoint_dir.mkdir(parents=True, exist_ok=True)
    start_epoch = 0
    latest_ckpt = find_latest_checkpoint(config.resolved_checkpoint_dir)
    if latest_ckpt is not None:
        logger.info("Resuming from checkpoint: %s", latest_ckpt)
        try:
            ckpt = torch.load(latest_ckpt, map_location=device, weights_only=False)
        except RuntimeError as e:
            logger.warning(
                "Checkpoint %s is corrupted (%s), skipping", latest_ckpt.name, e
            )
            ckpt = None
        if ckpt is not None:
            load_model = model._orig_mod if hasattr(model, "_orig_mod") else model
            try:
                load_model.load_state_dict(ckpt["model_state_dict"])
            except RuntimeError:
                # Vocab size changed or architecture mismatch — use migration
                resized = migrate_model_weights(load_model, ckpt["model_state_dict"])
                if resized:
                    logger.warning(
                        "Loaded checkpoint with resized/missing layers — architecture "
                        "changed. New layers keep random initialisation. "
                        "Optimizer state reset."
                    )
            else:
                try:
                    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                    scheduler.load_state_dict(ckpt["scheduler_state_dict"])
                except (ValueError, KeyError):
                    logger.warning(
                        "Optimizer param groups changed — resetting optimizer/scheduler state."
                    )
            start_epoch = ckpt["epoch"]
            logger.info(
                "Resumed at epoch %d (loss was %.4f)", start_epoch, ckpt["loss"]
            )

    # EMA state for loss normalisation (persists across epochs)
    loss_ema: dict[str, float] = {}

    # Live GUI
    gui: TrainingGUI | None = None
    if not args.no_gui:
        try:
            gui = TrainingGUI(
                total_epochs=config.epochs,
                batches_per_epoch=len(train_loader),
            )
        except Exception as e:
            logger.warning("Could not start training GUI: %s", e)
            gui = None

    # Training loop
    for epoch in range(start_epoch + 1, config.epochs + 1):
        # --- Hot-reload new games between epochs ---
        old_num_players = config.num_players
        old_num_teams = config.num_teams
        new_games, new_num_players, new_num_teams = dataset.reload()

        if new_games > 0:
            logger.info(
                "Hot-reload: %d new games added (%d total)",
                new_games,
                len(dataset),
            )

            # Check if vocab grew
            vocab_grew = (
                new_num_players > old_num_players or new_num_teams > old_num_teams
            )
            if vocab_grew:
                # Does the new vocab still fit in the padded embedding?
                fits_in_padding = (
                    new_num_players <= config.padded_num_players
                    and new_num_teams <= config.padded_num_teams
                )

                if fits_in_padding:
                    # Vocab fits in padding — just update config bookkeeping,
                    # no model rebuild or recompilation needed
                    logger.info(
                        "Vocab grew (players %d→%d, teams %d→%d) — "
                        "fits in padded capacity (players %d, teams %d), "
                        "skipping recompile",
                        old_num_players,
                        new_num_players,
                        old_num_teams,
                        new_num_teams,
                        config.padded_num_players,
                        config.padded_num_teams,
                    )
                    config = TransformerConfig(
                        **{
                            **{
                                f.name: getattr(config, f.name)
                                for f in config.__dataclass_fields__.values()
                            },
                            "num_players": new_num_players,
                            "num_teams": new_num_teams,
                        }
                    )
                else:
                    # Vocab exceeded padding — full rebuild required
                    logger.info(
                        "Vocab grew (players %d→%d, teams %d→%d) — "
                        "exceeded padded capacity, rebuilding model",
                        old_num_players,
                        new_num_players,
                        old_num_teams,
                        new_num_teams,
                    )
                    # Save current weights
                    save_model = (
                        model._orig_mod if hasattr(model, "_orig_mod") else model
                    )
                    old_state = save_model.state_dict()

                    # Rebuild config with new vocab sizes (padding re-applied)
                    config = TransformerConfig(
                        **{
                            **{
                                f.name: getattr(config, f.name)
                                for f in config.__dataclass_fields__.values()
                            },
                            "num_players": new_num_players,
                            "num_teams": new_num_teams,
                        }
                    )

                    # Build new model and migrate weights
                    model = CausalNBATransformer(config)
                    model = model.to(device)
                    resized = migrate_model_weights(model, old_state)
                    if resized:
                        logger.info("Resized layers: %s", resized)

                    # Re-compile
                    try:
                        model = torch.compile(model)
                    except Exception as e:
                        logger.warning("torch.compile failed after migration: %s", e)

                    # Rebuild optimizer (scheduler rebuilt below regardless)
                    optimizer = _build_optimizer(
                        model, config.learning_rate, config.weight_decay
                    )

            # Rebuild train/val split with the enlarged dataset
            total = len(dataset)
            val_size = max(1, int(total * 0.1))
            train_size = total - val_size
            train_dataset, val_dataset = random_split(
                dataset,
                [train_size, val_size],
                generator=torch.Generator().manual_seed(42),
            )
            logger.info("Re-split: %d train / %d val games", train_size, val_size)

            train_loader = DataLoader(
                train_dataset,
                batch_size=config.batch_size,
                shuffle=True,
                num_workers=0,
                drop_last=True,
                pin_memory=use_pin_memory,
            )
            val_loader = DataLoader(
                val_dataset,
                batch_size=config.batch_size,
                shuffle=False,
                num_workers=0,
                drop_last=False,
                pin_memory=use_pin_memory,
            )

            # Recompute scheduler for remaining epochs
            remaining_epochs = config.epochs - epoch + 1
            total_steps = remaining_epochs * len(train_loader)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=max(total_steps, 1),
            )

            # Update GUI batches_per_epoch
            if gui is not None:
                gui._state.batches_per_epoch = len(train_loader)
        else:
            logger.info("No new games since last epoch")

        epoch_start = time.monotonic()
        avg_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            device,
            epoch,
            loss_ema,
            config.loss_ema_decay,
            config.loss_weights,
            log_interval=config.log_interval,
            amp_dtype=amp_dtype,
            scaler=scaler,
            gui=gui,
        )
        epoch_time = time.monotonic() - epoch_start

        # Validation
        val_loss = evaluate(
            model,
            val_loader,
            device,
            loss_ema,
            config.loss_ema_decay,
            config.loss_weights,
            amp_dtype=amp_dtype,
        )

        logger.info(
            "Epoch %d/%d | Train Loss: %.4f | Val Loss: %.4f | Time: %.1fs",
            epoch,
            config.epochs,
            avg_loss,
            val_loss,
            epoch_time,
        )

        if gui is not None:
            gui.on_epoch_end(epoch, avg_loss, val_loss, epoch_time)

        # Save checkpoint
        checkpoint_path = (
            config.resolved_checkpoint_dir / f"base_model_epoch_{epoch}.pt"
        )
        save_model = model._orig_mod if hasattr(model, "_orig_mod") else model
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": save_model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "loss": avg_loss,
                "val_loss": val_loss,
                "config": config,
                "player_vocab": dataset.player_vocab,
                "team_vocab": dataset.team_vocab,
            },
            checkpoint_path,
        )
        logger.info("Saved checkpoint: %s", checkpoint_path)

        # Prune old checkpoints (keep last 10)
        prune_old_checkpoints(config.resolved_checkpoint_dir, epoch, keep=10)

    # Close GUI
    if gui is not None:
        gui.close()

    # Save final model
    final_path = config.resolved_checkpoint_dir / "base_model_final.pt"
    save_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    torch.save(
        {
            "model_state_dict": save_model.state_dict(),
            "config": config,
            "player_vocab": dataset.player_vocab,
            "team_vocab": dataset.team_vocab,
        },
        final_path,
    )
    logger.info("Training complete. Final model: %s", final_path)


if __name__ == "__main__":
    main()
