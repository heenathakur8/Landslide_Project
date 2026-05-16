"""
STEP 4 — PyTorch Dataset, U-Net Model, Training & Evaluation
Complete landslide segmentation pipeline.
"""

import os
import time
import numpy as np
from PIL import Image
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

# ── Config ───────────────────────────────────────────────────────────────────
CFG = dict(
    split_root   = './dataset/split/',
    num_classes  = 2,           # background=0, landslide=1
    in_channels  = 3,           # RGB; change to 4+ if you add DEM/NIR
    img_size     = 512,
    batch_size   = 2,
    num_epochs   = 2,
    lr           = 1e-4,
    weight_decay = 1e-4,
    device       = 'cuda' if torch.cuda.is_available() else 'cpu',
    checkpoint   = './checkpoints/best_model.pth',
    # class weights: give more weight to landslide (class 1) — adjust as needed
    class_weights= [0.3, 0.7],
)
# ─────────────────────────────────────────────────────────────────────────────


# ═══════════════════════════════════════════════════════════════════════════
# 1.  DATASET
# ═══════════════════════════════════════════════════════════════════════════

class LandslideDataset(Dataset):
    """
    Expects:
      split_root/{split}/images/  ← RGB .tif tiles
      split_root/{split}/labels/  ← single-channel .tif labels (0 or 1)
    """

    IMG_MEAN = [0.485, 0.456, 0.406]   # ImageNet stats — replace if you
    IMG_STD  = [0.229, 0.224, 0.225]   # compute your own dataset stats

    def __init__(self, split_root: str, split: str, augment: bool = False):
        self.img_dir   = Path(split_root) / split / 'images'
        self.label_dir = Path(split_root) / split / 'masks'
        self.fnames    = sorted(os.listdir(self.img_dir))
        self.augment   = augment

        self.img_tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(self.IMG_MEAN, self.IMG_STD),
        ])

    def __len__(self):
        return len(self.fnames)

    def _augment(self, img: Image.Image, lbl: Image.Image):
        """Consistent random flips for image + label."""
        if np.random.rand() > 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            lbl = lbl.transpose(Image.FLIP_LEFT_RIGHT)
        if np.random.rand() > 0.5:
            img = img.transpose(Image.FLIP_TOP_BOTTOM)
            lbl = lbl.transpose(Image.FLIP_TOP_BOTTOM)
        angle = np.random.choice([0, 90, 180, 270])
        if angle:
            img = img.rotate(angle)
            lbl = lbl.rotate(angle)
        return img, lbl

    def __getitem__(self, idx):
        fname = self.fnames[idx]
        img   = Image.open(self.img_dir   / fname).convert('RGB')
        lbl   = Image.open(self.label_dir / fname)

        if self.augment:
            img, lbl = self._augment(img, lbl)

        img_t = self.img_tf(img)                           # (C, H, W) float
        lbl_t = torch.from_numpy(np.array(lbl)).long()    # (H, W)    int64
        return img_t, lbl_t


# ═══════════════════════════════════════════════════════════════════════════
# 2.  U-NET ARCHITECTURE
# ═══════════════════════════════════════════════════════════════════════════

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool_conv = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_ch, out_ch))
    def forward(self, x):
        return self.pool_conv(x)


class Up(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up   = nn.ConvTranspose2d(in_ch, in_ch // 2, 2, stride=2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        # pad if necessary (odd input sizes)
        dy = skip.size(2) - x.size(2)
        dx = skip.size(3) - x.size(3)
        x  = F.pad(x, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        return self.conv(torch.cat([skip, x], dim=1))


class UNet(nn.Module):
    """
    Standard U-Net with 4 encoder / 4 decoder levels.
    Swap `in_channels` in CFG to handle extra bands (DEM, NIR, etc.).
    """
    def __init__(self, in_channels: int = 3, num_classes: int = 2):
        super().__init__()
        self.inc   = DoubleConv(in_channels, 64)
        self.down1 = Down(64,  128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        self.down4 = Down(512, 1024)
        self.up1   = Up(1024, 512)
        self.up2   = Up(512,  256)
        self.up3   = Up(256,  128)
        self.up4   = Up(128,   64)
        self.out   = nn.Conv2d(64, num_classes, 1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x  = self.up1(x5, x4)
        x  = self.up2(x,  x3)
        x  = self.up3(x,  x2)
        x  = self.up4(x,  x1)
        return self.out(x)            # (B, num_classes, H, W) logits


# ═══════════════════════════════════════════════════════════════════════════
# 3.  LOSSES
# ═══════════════════════════════════════════════════════════════════════════

class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs   = F.softmax(logits, dim=1)[:, 1]   # P(landslide)
        targets = targets.float()
        inter   = (probs * targets).sum()
        dice    = (2 * inter + self.smooth) / (probs.sum() + targets.sum() + self.smooth)
        return 1 - dice


class CombinedLoss(nn.Module):
    """Weighted CE + Dice — effective for imbalanced landslide masks."""
    def __init__(self, class_weights, dice_w=0.5):
        super().__init__()
        w         = torch.tensor(class_weights, dtype=torch.float)
        self.ce   = nn.CrossEntropyLoss(weight=w)
        self.dice = DiceLoss()
        self.dw   = dice_w

    def forward(self, logits, targets):
        self.ce.weight = self.ce.weight.to(logits.device)
        return (1 - self.dw) * self.ce(logits, targets) + \
               self.dw       * self.dice(logits, targets)


# ═══════════════════════════════════════════════════════════════════════════
# 4.  METRICS
# ═══════════════════════════════════════════════════════════════════════════

class SegMetrics:
    """Pixel-level binary segmentation metrics (landslide = class 1)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.tp = self.fp = self.fn = self.tn = 0

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        """preds: (B,H,W) int64 predictions, targets: (B,H,W) int64 labels."""
        p = (preds == 1)
        t = (targets == 1)
        self.tp += (p &  t).sum().item()
        self.fp += (p & ~t).sum().item()
        self.fn += (~p &  t).sum().item()
        self.tn += (~p & ~t).sum().item()

    @property
    def precision(self):
        return self.tp / (self.tp + self.fp + 1e-8)

    @property
    def recall(self):
        return self.tp / (self.tp + self.fn + 1e-8)

    @property
    def f1(self):
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r + 1e-8)

    @property
    def iou(self):
        return self.tp / (self.tp + self.fp + self.fn + 1e-8)

    @property
    def accuracy(self):
        total = self.tp + self.fp + self.fn + self.tn
        return (self.tp + self.tn) / (total + 1e-8)

    def summary(self) -> dict:
        return dict(accuracy=self.accuracy, precision=self.precision,
                    recall=self.recall, f1=self.f1, iou=self.iou)


# ═══════════════════════════════════════════════════════════════════════════
# 5.  TRAINING LOOP
# ═══════════════════════════════════════════════════════════════════════════

def train_one_epoch(model, loader, optimizer, criterion, device) -> float:
    model.train()
    total_loss = 0.0
    for imgs, lbls in loader:
        imgs, lbls = imgs.to(device), lbls.to(device)
        optimizer.zero_grad()
        logits = model(imgs)
        loss   = criterion(logits, lbls)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, criterion, device) -> tuple[float, dict]:
    model.eval()
    metrics    = SegMetrics()
    total_loss = 0.0
    for imgs, lbls in loader:
        imgs, lbls = imgs.to(device), lbls.to(device)
        logits     = model(imgs)
        loss       = criterion(logits, lbls)
        total_loss += loss.item()
        preds      = logits.argmax(dim=1)
        metrics.update(preds.cpu(), lbls.cpu())
    return total_loss / len(loader), metrics.summary()


# ═══════════════════════════════════════════════════════════════════════════
# 6.  MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    cfg    = CFG
    device = torch.device(cfg['device'])
    print(f"Using device: {device}")

    # ── Data ────────────────────────────────────────────────────────────────
    train_ds = LandslideDataset(cfg['split_root'], 'train', augment=True)
    val_ds   = LandslideDataset(cfg['split_root'], 'val',   augment=False)
    test_ds  = LandslideDataset(cfg['split_root'], 'test',  augment=False)

    train_dl = DataLoader(train_ds, batch_size=cfg['batch_size'],
                          shuffle=True,  num_workers=4, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=cfg['batch_size'],
                          shuffle=False, num_workers=4, pin_memory=True)
    test_dl  = DataLoader(test_ds,  batch_size=cfg['batch_size'],
                          shuffle=False, num_workers=4, pin_memory=True)

    print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

    # ── Model ────────────────────────────────────────────────────────────────
    model     = UNet(in_channels=cfg['in_channels'],
                     num_classes=cfg['num_classes']).to(device)
    criterion = CombinedLoss(cfg['class_weights']).to(device)
    optimizer = AdamW(model.parameters(),
                      lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg['num_epochs'])

    os.makedirs(os.path.dirname(cfg['checkpoint']), exist_ok=True)

    # ── Training ─────────────────────────────────────────────────────────────
    best_iou = 0.0
    for epoch in range(1, cfg['num_epochs'] + 1):
        t0        = time.time()
        train_loss = train_one_epoch(model, train_dl, optimizer, criterion, device)
        val_loss, val_m = evaluate(model, val_dl, criterion, device)
        scheduler.step()

        elapsed = time.time() - t0
        print(
            f"Epoch [{epoch:03d}/{cfg['num_epochs']}] "
            f"| Train Loss: {train_loss:.4f} "
            f"| Val Loss: {val_loss:.4f} "
            f"| IoU: {val_m['iou']:.4f} "
            f"| F1: {val_m['f1']:.4f} "
            f"| Acc: {val_m['accuracy']:.4f} "
            f"| {elapsed:.1f}s"
        )

        if val_m['iou'] > best_iou:
            best_iou = val_m['iou']
            torch.save({
                'epoch':      epoch,
                'model':      model.state_dict(),
                'optimizer':  optimizer.state_dict(),
                'val_iou':    best_iou,
                'val_metrics':val_m,
                'cfg':        cfg,
            }, cfg['checkpoint'])
            print(f"  ✓ New best IoU {best_iou:.4f} — checkpoint saved.")

    # ── Final Test Evaluation ─────────────────────────────────────────────────
    print("\n── Test Evaluation ─────────────────────────────────────────────")
    ckpt = torch.load(cfg['checkpoint'], map_location=device)
    model.load_state_dict(ckpt['model'])
    _, test_m = evaluate(model, test_dl, criterion, device)
    for k, v in test_m.items():
        print(f"  {k:12s}: {v:.4f}")


if __name__ == '__main__':
    main()
