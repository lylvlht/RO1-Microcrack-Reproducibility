"""Read-only checkpoint audit for the retrospective EL microcrack study.

Outputs are written only to the companion workspace directory. This is not a
new blind test: the original manuscript has already examined these test cases.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import os

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter
import torch
from torch import nn
from torch.nn import functional as F


DATASET_ROOT = Path(os.environ.get('BENCHMARK_EL_ROOT', '.')).resolve()
ROOT = Path(os.environ.get('BEYONDDICE_LEGACY_ROOT', '.')).resolve()
MANIFEST = ROOT / 'BASELINE_SAMPLE_MANIFEST.csv'
BASELINE = ROOT / 'UNet_best.pt'
SR = ROOT / 'SR_best.pt'
OUT = Path(__file__).resolve().parent / 'audit'
SIZE = 256
WEAK_CUT = 0.4641659359137217


class Block(nn.Module):
    def __init__(self, a: int, b: int):
        super().__init__()
        self.n = nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                               nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.n(x)


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1, self.e2, self.e3, self.e4 = Block(3, 32), Block(32, 64), Block(64, 128), Block(128, 256)
        self.b = Block(256, 512)
        self.u4, self.d4 = nn.ConvTranspose2d(512, 256, 2, 2), Block(512, 256)
        self.u3, self.d3 = nn.ConvTranspose2d(256, 128, 2, 2), Block(256, 128)
        self.u2, self.d2 = nn.ConvTranspose2d(128, 64, 2, 2), Block(128, 64)
        self.u1, self.d1 = nn.ConvTranspose2d(64, 32, 2, 2), Block(64, 32)
        self.out = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(F.max_pool2d(e1, 2)); e3 = self.e3(F.max_pool2d(e2, 2))
        e4 = self.e4(F.max_pool2d(e3, 2)); b = self.b(F.max_pool2d(e4, 2))
        d4 = self.d4(torch.cat([self.u4(b), e4], 1)); d3 = self.d3(torch.cat([self.u3(d4), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1)); d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(d1)


def resolve_data_path(path: str) -> Path:
    p = Path(path)
    candidates = [p, DATASET_ROOT / p]
    if p.parts and p.parts[0] == 'dataset_20221008':
        candidates.append(DATASET_ROOT / Path(*p.parts[1:]))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Cannot resolve {path}; set BENCHMARK_EL_ROOT to the dataset release root")


def resolve_image(path: str) -> Path:
    p = resolve_data_path(path)
    if p.is_file():
        return p
    q = p.parent / 'el_images_train_or' / p.name
    if q.is_file():
        return q
    raise FileNotFoundError(path)


def records(split: str):
    with MANIFEST.open(newline='', encoding='utf-8-sig') as f:
        return [r for r in csv.DictReader(f) if r['formal_split'] == split and r['is_augmented'] == '0']


def load_one(row):
    image = np.asarray(Image.open(resolve_image(row['image_path'])).convert('L').resize((SIZE, SIZE), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    mask = np.asarray(Image.open(row['mask_path']).resize((SIZE, SIZE), Image.Resampling.NEAREST), dtype=np.uint8)
    target = (mask == 10) | (mask == 14)
    x = torch.from_numpy(np.repeat(image[None], 3, axis=0))
    return x, target


def model_from(path: Path, device):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    weights = saved['model']
    weights = {k.replace('.net.', '.n.'): v for k, v in weights.items()}
    model = UNet().to(device)
    model.load_state_dict(weights, strict=True)
    model.eval()
    return model


def common_loss(logits, y):
    bce = F.binary_cross_entropy_with_logits(logits, y)
    p = torch.sigmoid(logits)
    num = 2 * (p * y).sum(dim=(2, 3)) + 1e-6
    den = p.sum(dim=(2, 3)) + y.sum(dim=(2, 3)) + 1e-6
    return bce + (1 - num / den).mean()


def visibility_weights(image, target):
    """9x9 local contrast; reflect image and zero-pad binary annotation."""
    radius = 4
    a = np.pad(image, radius, mode='reflect').astype(np.float64)
    bg = np.pad(~target, radius, mode='constant', constant_values=True).astype(np.float64)
    trim = (slice(radius, -radius), slice(radius, -radius))
    count = uniform_filter(bg, size=9, mode='constant')[trim] * 81
    total = uniform_filter(a * bg, size=9, mode='constant')[trim] * 81
    total_sq = uniform_filter(a * a * bg, size=9, mode='constant')[trim] * 81
    mean = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    var = np.maximum(0, np.divide(total_sq, count, out=np.zeros_like(total_sq), where=count > 0) - mean * mean)
    visibility = np.abs(image - mean) / (np.sqrt(var) + 1e-6)
    visibility[count < 5] = np.inf
    raw = target.astype(np.float32) * np.where(visibility <= WEAK_CUT, 2.0, 0.5)
    if target.any():
        raw /= raw[target].mean()
    return raw.astype(np.float32), visibility


def sr_loss(logits, y, weights):
    pixel_bce = F.binary_cross_entropy_with_logits(logits, y, reduction='none')
    auxiliary = (pixel_bce * weights).sum() / weights.sum().clamp_min(1)
    return common_loss(logits, y) + 0.05 * auxiliary


def audit_development_loss(path: Path, device):
    model = model_from(path, device)
    rows = records('development')
    losses = []
    with torch.inference_mode():
        for start in range(0, len(rows), 8):
            batch = [load_one(r) for r in rows[start:start+8]]
            x = torch.stack([z[0] for z in batch]).to(device)
            y = torch.from_numpy(np.stack([z[1] for z in batch]).astype(np.float32))[:, None].to(device)
            losses.append(common_loss(model(x), y).item())
    return float(np.mean(losses))


def audit_sr_development_loss(device):
    model = model_from(SR, device)
    rows = records('development')
    losses, weak_counts, invalid_counts = [], [], []
    with torch.inference_mode():
        for start in range(0, len(rows), 8):
            batch = [load_one(r) for r in rows[start:start+8]]
            x = torch.stack([z[0] for z in batch]).to(device)
            y = torch.from_numpy(np.stack([z[1] for z in batch]).astype(np.float32))[:, None].to(device)
            w_list = []
            for z in batch:
                w, visibility = visibility_weights(z[0][0].numpy(), z[1])
                w_list.append(w)
                weak_counts.append(int(np.count_nonzero(z[1] & (visibility <= WEAK_CUT))))
                invalid_counts.append(int(np.count_nonzero(z[1] & ~np.isfinite(visibility))))
            weights = torch.from_numpy(np.stack(w_list))[:, None].to(device)
            losses.append(sr_loss(model(x), y, weights).item())
    return {'loss': float(np.mean(losses)), 'weak_pixels': sum(weak_counts), 'invalid_pixels': sum(invalid_counts)}


def run(split: str, label: str, path: Path, threshold: float, device):
    model = model_from(path, device)
    tally = dict(tp=0, fp=0, fn=0, samples=0)
    rows = records(split)
    with torch.inference_mode():
        for row in rows:
            x, truth = load_one(row)
            prob = torch.sigmoid(model(x[None].to(device)))[0, 0].cpu().numpy()
            pred = prob >= threshold
            tally['tp'] += int(np.count_nonzero(pred & truth))
            tally['fp'] += int(np.count_nonzero(pred & ~truth))
            tally['fn'] += int(np.count_nonzero(~pred & truth))
            tally['samples'] += 1
    tp, fp, fn = tally['tp'], tally['fp'], tally['fn']
    tally.update(dice=2*tp/(2*tp+fp+fn), precision=tp/(tp+fp), recall=tp/(tp+fn))
    print(split, label, json.dumps(tally), flush=True)
    return tally


def main():
    import sys
    split = sys.argv[1] if len(sys.argv) > 1 else 'validation'
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    OUT.mkdir(parents=True, exist_ok=True)
    if split == 'development_loss':
        result = {'baseline_common_loss': audit_development_loss(BASELINE, device),
                  'sr_common_loss_without_auxiliary': audit_development_loss(SR, device),
                  'sr_full_loss': audit_sr_development_loss(device)}
        print(json.dumps(result), flush=True)
    else:
        result = {'split': split, 'device': str(device), 'baseline': run(split, 'baseline', BASELINE, 0.75, device),
                  'sr': run(split, 'sr', SR, 0.95, device)}
    (OUT / f'{split}_reproduction.json').write_text(json.dumps(result, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
