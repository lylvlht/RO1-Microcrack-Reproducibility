"""Corrected-manifest five-seed U-Net, UE and SR training.

The protocol excludes the known contradictory duplicate-image pair and all
derived augmentations. Test images and masks are not opened by this script.
Completed arms are skipped; partial arms require explicit inspection.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parent
OUTPUT = PACKAGE_ROOT / "runs"
import reproducibility_core as core  # noqa: E402


PROTOCOL_PATH = PACKAGE_ROOT / "protocol" / "PROTOCOL_PORTABLE.json"
PROTOCOL = json.loads(PROTOCOL_PATH.read_text())
MANIFEST = PACKAGE_ROOT / PROTOCOL["data"]["manifest"]
SEEDS = [int(value) for value in PROTOCOL["paired_seeds"]]
ARMS = list(PROTOCOL["arms"])
EXPECTED = {"train": 1430, "development": 102, "validation": 69, "test": 103}
EXCLUDED_STEMS = {"CFVS_00015_r7_c4", "CFVS_00016_r7_c4"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def log(message: str) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
    print(line, flush=True)
    with (OUTPUT / "training.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def write_status(stage: str, **extra) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    payload = {"stage": stage, "unix_time": time.time(), **extra}
    temporary = OUTPUT / "status.json.tmp"
    temporary.write_text(json.dumps(payload, indent=2))
    temporary.replace(OUTPUT / "status.json")


def records(split: str) -> list[dict[str, str]]:
    with MANIFEST.open(newline="", encoding="utf-8-sig") as handle:
        return [row for row in csv.DictReader(handle) if row["formal_split"] == split]


class CachedDataset(Dataset):
    def __init__(self, rows: list[dict[str, str]], with_weights: bool):
        self.rows = rows
        self.images: list[np.ndarray] = []
        self.masks: list[np.ndarray] = []
        self.weights: list[np.ndarray] = []
        for row in rows:
            image = np.asarray(
                Image.open(core.resolve_image(row["image_path"]))
                .convert("L")
                .resize((256, 256), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
            mask = np.asarray(
                Image.open(core.resolve_data_path(row["mask_path"])).resize((256, 256), Image.Resampling.NEAREST),
                dtype=np.uint8,
            )
            target = (mask == 10) | (mask == 14)
            self.images.append(image)
            self.masks.append(target.astype(np.uint8))
            if with_weights:
                weight, _ = core.visibility_weights(image.astype(np.float32) / 255.0, target)
                self.weights.append(weight.astype(np.float16))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        image = torch.from_numpy(self.images[index].astype(np.float32) / 255.0).unsqueeze(0).expand(3, -1, -1)
        target = torch.from_numpy(self.masks[index].astype(np.float32)).unsqueeze(0)
        if self.weights:
            weight = torch.from_numpy(self.weights[index].astype(np.float32)).unsqueeze(0)
        else:
            weight = torch.zeros_like(target)
        return image, target, weight


def loss_for(arm: str, logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if arm == "unet_common_loss":
        return core.common_loss(logits, target)
    pixel_bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    if arm == "ue_lambda_0.05":
        auxiliary = (pixel_bce * target).sum() / target.sum().clamp_min(1)
        return core.common_loss(logits, target) + 0.05 * auxiliary
    if arm == "sr_lambda_0.05":
        auxiliary = (pixel_bce * weight).sum() / weight.sum().clamp_min(1)
        return core.common_loss(logits, target) + 0.05 * auxiliary
    raise ValueError(f"Unknown arm: {arm}")


def predict(model: torch.nn.Module, dataset: CachedDataset, device: torch.device):
    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0)
    probabilities, targets = [], []
    model.eval()
    with torch.inference_mode():
        for image, target, _ in loader:
            probability = torch.sigmoid(model(image.to(device))).cpu().numpy()[:, 0]
            probabilities.append(probability)
            targets.append(target.numpy()[:, 0] > 0.5)
    return np.concatenate(probabilities), np.concatenate(targets)


def threshold_grid(probability: np.ndarray, target: np.ndarray) -> list[dict[str, float | int | None]]:
    rows = []
    for threshold in np.arange(0.10, 0.951, 0.05):
        prediction = probability >= threshold
        tp = int(np.count_nonzero(prediction & target))
        fp = int(np.count_nonzero(prediction & ~target))
        fn = int(np.count_nonzero(~prediction & target))
        rows.append(
            {
                "threshold": round(float(threshold), 2),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "dice": 2 * tp / (2 * tp + fp + fn),
                "precision": tp / (tp + fp) if tp + fp else None,
                "recall": tp / (tp + fn),
            }
        )
    return rows


def train_one(seed: int, arm: str, data: dict[str, CachedDataset], device: torch.device) -> None:
    folder = OUTPUT / str(seed) / arm
    complete = folder / "complete.json"
    if complete.is_file():
        log(f"SKIP completed seed={seed} arm={arm}")
        return
    if folder.exists() and any(folder.iterdir()):
        raise RuntimeError(f"Partial run requires inspection before resume: {folder}")
    folder.mkdir(parents=True, exist_ok=True)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = core.UNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(data["train"], batch_size=8, shuffle=True, num_workers=0, generator=generator)
    development_loader = DataLoader(data["development"], batch_size=8, shuffle=False, num_workers=0)

    best_loss = float("inf")
    best_epoch = 0
    history = []
    started = time.time()
    for epoch in range(1, 21):
        write_status("training", seed=seed, arm=arm, epoch=epoch, completed_runs=count_complete())
        model.train()
        training_losses = []
        for image, target, weight in train_loader:
            image, target, weight = image.to(device), target.to(device), weight.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for(arm, model(image), target, weight)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss seed={seed} arm={arm} epoch={epoch}")
            loss.backward()
            optimizer.step()
            training_losses.append(float(loss.detach().cpu()))

        model.eval()
        development_losses = []
        with torch.inference_mode():
            for image, target, weight in development_loader:
                image, target, weight = image.to(device), target.to(device), weight.to(device)
                development_losses.append(float(loss_for(arm, model(image), target, weight).detach().cpu()))
        development_loss = float(np.mean(development_losses))
        item = {
            "epoch": epoch,
            "train_loss": float(np.mean(training_losses)),
            "development_loss": development_loss,
        }
        history.append(item)
        if development_loss < best_loss:
            best_loss = development_loss
            best_epoch = epoch
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "seed": seed,
                    "arm": arm,
                    "manifest_sha256": sha256(MANIFEST),
                    "protocol_sha256": sha256(PROTOCOL_PATH),
                },
                folder / "best.pt",
            )
        (folder / "history.json").write_text(json.dumps(history, indent=2))
        log(
            f"seed={seed} arm={arm} epoch={epoch}/20 train={item['train_loss']:.6f} "
            f"development={development_loss:.6f} best_epoch={best_epoch} elapsed={time.time()-started:.0f}s"
        )

    state = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    probability, target = predict(model, data["validation"], device)
    grid = threshold_grid(probability, target)
    selected = max(grid, key=lambda item: item["dice"])
    np.savez_compressed(
        folder / "validation_probabilities.npz",
        sample_ids=np.array([row["sample_id"] for row in data["validation"].rows]),
        probabilities=probability,
    )
    (folder / "validation_grid.json").write_text(json.dumps(grid, indent=2))
    complete.write_text(
        json.dumps(
            {
                "seed": seed,
                "arm": arm,
                "best_epoch": best_epoch,
                "best_development_loss": best_loss,
                "validation_selected": selected,
                "manifest_sha256": sha256(MANIFEST),
                "protocol_sha256": sha256(PROTOCOL_PATH),
                "test_images_accessed": False,
                "elapsed_seconds": time.time() - started,
            },
            indent=2,
        )
    )
    log(
        f"COMPLETE seed={seed} arm={arm} threshold={selected['threshold']:.2f} "
        f"validation_dice={selected['dice']:.6f}"
    )
    del model, optimizer
    if device.type == "mps":
        torch.mps.empty_cache()


def count_complete() -> int:
    return sum((OUTPUT / str(seed) / arm / "complete.json").is_file() for seed in SEEDS for arm in ARMS)


def preflight() -> dict[str, list[dict[str, str]]]:
    if sha256(MANIFEST) != PROTOCOL["data"]["manifest_sha256"]:
        raise RuntimeError("Corrected manifest hash does not match frozen protocol")
    split_rows = {split: records(split) for split in EXPECTED}
    for split, expected in EXPECTED.items():
        if len(split_rows[split]) != expected:
            raise RuntimeError(f"Unexpected {split} count: {len(split_rows[split])} != {expected}")
    if any(row["original_stem"] in EXCLUDED_STEMS for rows in split_rows.values() for row in rows):
        raise RuntimeError("Excluded contradictory records remain in corrected manifest")
    groups = {split: {row["formal_source_id"] for row in rows} for split, rows in split_rows.items()}
    names = list(groups)
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            overlap = groups[left] & groups[right]
            if overlap:
                raise RuntimeError(f"Source-group leakage: {left}, {right}, {sorted(overlap)}")
    return split_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if not args.all and args.seed is None and not args.preflight_only:
        raise ValueError("Use --all, --seed, or --preflight-only")
    if args.seed is not None and args.seed not in SEEDS:
        raise ValueError("Seed is not in the frozen protocol")

    write_status("preflight", completed_runs=count_complete())
    split_rows = preflight()
    log(
        f"PRECHECK PASS manifest={sha256(MANIFEST)} counts={{{', '.join(f'{k}:{len(v)}' for k, v in split_rows.items())}}}; "
        "test images and masks remain unopened"
    )
    if args.preflight_only:
        write_status("preflight_complete", completed_runs=count_complete())
        return

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if device.type != "mps":
        raise RuntimeError("MPS unavailable; refusing lengthy CPU training")
    selected_seeds = SEEDS if args.all else [args.seed]
    selected_arms = [args.arm] if args.arm else ARMS
    write_status("caching", completed_runs=count_complete(), seeds=selected_seeds, arms=selected_arms)
    data = {
        split: CachedDataset(split_rows[split], with_weights=True)
        for split in ["train", "development", "validation"]
    }
    for seed in selected_seeds:
        for arm in selected_arms:
            train_one(seed, arm, data, device)
    completed = count_complete()
    stage = "training_complete" if completed == len(SEEDS) * len(ARMS) else "partial_training_complete"
    write_status(stage, completed_runs=completed, total_runs=len(SEEDS) * len(ARMS))
    log(f"{stage.upper()} completed_runs={completed}/{len(SEEDS) * len(ARMS)}")


if __name__ == "__main__":
    main()
