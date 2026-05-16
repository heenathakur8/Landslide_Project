"""
step18_hard_negative_mining.py — Hard Negative Mining Pipeline
==============================================================
Fixes the "buildings detected as landslide" problem by:

  1. Downloading SpaceNet urban tiles (Las Vegas — smallest dataset, ~1.5 GB)
  2. Running your trained U-Net on those tiles
  3. Keeping ONLY tiles where model incorrectly predicts landslide (false positives)
  4. Creating all-zero masks for those tiles (they are background, not landslide)
  5. Mixing hard negatives with your original landslide data (60/40 ratio)
  6. Fine-tuning the U-Net for 15 epochs on the mixed dataset

Usage:
  python step18_hard_negative_mining.py --step download   # step 1
  python step18_hard_negative_mining.py --step mine       # steps 2-4
  python step18_hard_negative_mining.py --step finetune   # steps 5-6
  python step18_hard_negative_mining.py                   # all steps
"""

import os
import argparse
import random
import shutil
import numpy as np
from pathlib import Path
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

# ── Paths ─────────────────────────────────────────────────────────────────────
_HERE        = Path(__file__).resolve().parent
CKPT_DIR     = _HERE / "checkpoints"
UNET_CKPT    = CKPT_DIR / "best_model.pth"
FINETUNED    = CKPT_DIR / "best_model_finetuned.pth"   # output

SPACENET_DIR = _HERE / "data" / "spacenet"             # raw SpaceNet tiles
HN_DIR       = _HERE / "data" / "hard_negatives"       # mined false positives
MIXED_DIR    = _HERE / "data" / "mixed_training"       # final training set

for d in [SPACENET_DIR, HN_DIR, MIXED_DIR,
          HN_DIR/"images", HN_DIR/"masks",
          MIXED_DIR/"train"/"images", MIXED_DIR/"train"/"masks",
          MIXED_DIR/"val"/"images",   MIXED_DIR/"val"/"masks"]:
    d.mkdir(parents=True, exist_ok=True)

# ── Config ────────────────────────────────────────────────────────────────────
CFG = dict(
    # Mining thresholds
    false_positive_threshold = 0.05,   # tile kept if >5% pixels predicted landslide
    max_hard_negatives       = 500,    # cap — don't mine more than this many tiles

    # Mix ratio
    landslide_ratio  = 0.60,           # 60% original landslide data
    negative_ratio   = 0.40,           # 40% hard negatives

    # Fine-tuning
    finetune_epochs  = 15,
    finetune_lr      = 5e-5,           # lower LR than original training
    batch_size       = 2,
    img_size         = 512,
    device           = "cuda" if torch.cuda.is_available() else "cpu",

    # Paths to your ORIGINAL landslide training data (from step2 split)
    original_img_dir = str(_HERE / "dataset" / "split" / "train" / "images"),
    original_lbl_dir = str(_HERE / "dataset" / "split" / "train" / "labels"),
)

IMG_MEAN = [0.485, 0.456, 0.406]
IMG_STD  = [0.229, 0.224, 0.225]


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1 — DOWNLOAD SPACENET URBAN TILES
# ═══════════════════════════════════════════════════════════════════════════════

def download_spacenet():
    """
    SpaceNet is hosted on AWS S3 (requester-pays) and via academic portals.
    This function prints exact download instructions since direct download
    requires either an AWS account or registration.

    Recommended: SpaceNet 2 — Las Vegas (smallest, ~1.5 GB RGB tiles)
    Alternative: Use any city RGB satellite images with no landslides.
    """
    print("\n── SpaceNet Download Instructions ──────────────────────────────────")
    print("""
Option A — AWS CLI (fastest, requires free AWS account):
  pip install awscli
  aws s3 ls s3://spacenet-dataset/ --request-payer requester
  aws s3 cp s3://spacenet-dataset/spacenet/SN2_buildings/train/AOI_2_Vegas/ \\
            ./data/spacenet/vegas/ --recursive --request-payer requester

Option B — SpaceNet on Radiant MLHub (free registration):
  1. Go to: https://mlhub.earth/datasets
  2. Search "SpaceNet 2"
  3. Download Vegas or Paris dataset (~1-2 GB)
  4. Extract RGB images to: ./data/spacenet/images/

Option C — Use any urban satellite imagery (no SpaceNet needed):
  If you have any RGB satellite images of cities WITHOUT landslides,
  copy them to: ./data/spacenet/images/
  The mining script will use whatever .tif / .png / .jpg files it finds.

Option D — Quick test with free Sentinel-2 urban tiles:
  Download a few Sentinel-2 tiles over Delhi/Mumbai from:
  https://browser.dataspace.copernicus.eu
  (Any Indian city works — definitely no landslides there)
  Save RGB exports to: ./data/spacenet/images/

After downloading, run:
  python step18_hard_negative_mining.py --step mine
""")

    # Check if images are already there
    img_dir  = SPACENET_DIR / "images"
    img_dir.mkdir(exist_ok=True)
    existing = list(img_dir.glob("*.tif")) + \
               list(img_dir.glob("*.png")) + \
               list(img_dir.glob("*.jpg"))
    if existing:
        print(f"  Found {len(existing)} images already in {img_dir}")
        print("  → Ready to mine. Run: python step18_hard_negative_mining.py --step mine")
    else:
        print(f"  Waiting for images in: {img_dir.resolve()}")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2-4 — HARD NEGATIVE MINING
# ═══════════════════════════════════════════════════════════════════════════════

def load_unet():
    """Load trained U-Net from checkpoint."""
    if not UNET_CKPT.exists():
        raise FileNotFoundError(
            f"U-Net checkpoint not found: {UNET_CKPT}\n"
            "Run step4_train.py first."
        )
    from step4_train import UNet
    device = torch.device(CFG["device"])
    ckpt   = torch.load(UNET_CKPT, map_location=device)
    cfg    = ckpt.get("cfg", {})
    model  = UNet(in_channels=cfg.get("in_channels", 3),
                  num_classes=cfg.get("num_classes", 2)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"  U-Net loaded — epoch {ckpt.get('epoch','?')}, "
          f"val IoU {ckpt.get('val_iou',0):.3f}")
    return model, device


_infer_tf = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),
    transforms.Normalize(IMG_MEAN, IMG_STD),
])


@torch.no_grad()
def predict_landslide_pct(model, device, img_path: Path) -> float:
    """
    Run U-Net on one image tile.
    Returns % of pixels predicted as landslide (0-100).
    """
    try:
        img    = Image.open(img_path).convert("RGB")
        tensor = _infer_tf(img).unsqueeze(0).to(device)
        logits = model(tensor)
        pred   = logits.argmax(dim=1).squeeze().cpu().numpy()
        return float(pred.mean() * 100)
    except Exception as e:
        print(f"    [WARN] Could not process {img_path.name}: {e}")
        return 0.0


def crop_to_tiles(img_path: Path, tile_size: int = 512) -> list[np.ndarray]:
    """
    Crop a large image into 512×512 tiles for inference.
    Returns list of PIL Images.
    """
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    tiles = []
    for y in range(0, h - tile_size + 1, tile_size):
        for x in range(0, w - tile_size + 1, tile_size):
            tile = img.crop((x, y, x + tile_size, y + tile_size))
            tiles.append(tile)
    # If image smaller than tile_size just use it directly
    if not tiles:
        tiles.append(img.resize((tile_size, tile_size)))
    return tiles


def run_mining():
    """
    Run U-Net on all SpaceNet urban images.
    Keep tiles where model predicts > threshold% landslide.
    Save those tiles + all-zero masks as hard negatives.
    """
    img_dir = SPACENET_DIR / "images"
    all_imgs = (list(img_dir.glob("*.tif")) +
                list(img_dir.glob("*.png")) +
                list(img_dir.glob("*.jpg")))

    if not all_imgs:
        print(f"\n  [ERROR] No images found in {img_dir}")
        print("  Run: python step18_hard_negative_mining.py --step download")
        return 0

    print(f"\n  Found {len(all_imgs)} SpaceNet images to process …")
    model, device = load_unet()

    threshold  = CFG["false_positive_threshold"]
    max_tiles  = CFG["max_hard_negatives"]
    mined      = 0
    checked    = 0

    for img_path in all_imgs:
        if mined >= max_tiles:
            print(f"  Reached cap of {max_tiles} hard negatives — stopping.")
            break

        # Crop large images into tiles
        tiles = crop_to_tiles(img_path)

        for t_idx, tile_pil in enumerate(tiles):
            if mined >= max_tiles:
                break

            # Run inference on this tile
            tensor    = _infer_tf(tile_pil).unsqueeze(0).to(device)
            with torch.no_grad():
                logits = model(tensor)
                pred   = logits.argmax(dim=1).squeeze().cpu().numpy()

            land_pct = float(pred.mean() * 100)
            checked += 1

            if land_pct > threshold * 100:
                # This is a false positive — model wrongly predicted landslide
                # Save image tile + all-zero mask (correct label = background)
                fname = f"hn_{img_path.stem}_t{t_idx:04d}.png"

                tile_512 = tile_pil.resize((512, 512))
                tile_512.save(HN_DIR / "images" / fname)

                # All-zero mask = no landslide (correct label for urban area)
                zero_mask = Image.fromarray(
                    np.zeros((512, 512), dtype=np.uint8)
                )
                zero_mask.save(HN_DIR / "masks" / fname)

                mined += 1
                if mined % 50 == 0 or mined <= 5:
                    print(f"    Mined {mined:4d} | {img_path.name} tile {t_idx} "
                          f"| false+ rate: {land_pct:.1f}%")

    print(f"\n  Mining complete.")
    print(f"  Checked  : {checked} tiles")
    print(f"  Mined    : {mined} hard negatives")
    print(f"  Saved to : {HN_DIR}")

    if mined < 50:
        print("\n  [WARN] Fewer than 50 hard negatives found.")
        print("  This means your model is already handling urban areas reasonably,")
        print("  OR your SpaceNet images are very similar to training data.")
        print("  Consider lowering false_positive_threshold in CFG.")

    return mined


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 5 — BUILD MIXED TRAINING DATASET (60% landslide + 40% hard negatives)
# ═══════════════════════════════════════════════════════════════════════════════

def build_mixed_dataset():
    """
    Mix original landslide tiles with hard negatives at 60/40 ratio.
    Splits into train (80%) and val (20%).
    """
    orig_imgs = sorted(Path(CFG["original_img_dir"]).glob("*.tif")) + \
                sorted(Path(CFG["original_img_dir"]).glob("*.png"))
    orig_lbls = sorted(Path(CFG["original_lbl_dir"]).glob("*.tif")) + \
                sorted(Path(CFG["original_lbl_dir"]).glob("*.png"))

    hn_imgs   = sorted((HN_DIR / "images").glob("*.png"))
    hn_masks  = sorted((HN_DIR / "masks").glob("*.png"))

    if not orig_imgs:
        print(f"  [ERROR] No original training images found in {CFG['original_img_dir']}")
        return
    if not hn_imgs:
        print("  [ERROR] No hard negatives found. Run mining step first.")
        return

    # Determine target counts from ratio
    total_orig  = len(orig_imgs)
    target_hn   = int(total_orig * CFG["negative_ratio"] / CFG["landslide_ratio"])
    actual_hn   = min(target_hn, len(hn_imgs))

    print(f"\n  Original landslide tiles : {total_orig}")
    print(f"  Hard negatives available : {len(hn_imgs)}")
    print(f"  Hard negatives to use    : {actual_hn} "
          f"(target for {CFG['negative_ratio']*100:.0f}% ratio)")

    # Sample hard negatives
    random.seed(42)
    selected_hn_imgs  = random.sample(hn_imgs,  actual_hn)
    selected_hn_masks = [HN_DIR / "masks" / p.name for p in selected_hn_imgs]

    # All pairs
    all_pairs = (
        list(zip(orig_imgs, orig_lbls)) +
        list(zip(selected_hn_imgs, selected_hn_masks))
    )
    random.shuffle(all_pairs)

    # 80/20 train/val split
    split_idx   = int(len(all_pairs) * 0.8)
    train_pairs = all_pairs[:split_idx]
    val_pairs   = all_pairs[split_idx:]

    def copy_pairs(pairs, split):
        img_out = MIXED_DIR / split / "images"
        msk_out = MIXED_DIR / split / "masks"
        for i, (img_p, msk_p) in enumerate(pairs):
            shutil.copy2(img_p, img_out / img_p.name)
            shutil.copy2(msk_p, msk_out / msk_p.name)
        print(f"  {split:5s}: {len(pairs)} pairs copied")

    copy_pairs(train_pairs, "train")
    copy_pairs(val_pairs,   "val")

    print(f"\n  Mixed dataset ready at: {MIXED_DIR}")
    print(f"  Landslide : {total_orig} ({CFG['landslide_ratio']*100:.0f}%)")
    print(f"  Urban HN  : {actual_hn} ({CFG['negative_ratio']*100:.0f}%)")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 6 — FINE-TUNE U-NET ON MIXED DATASET
# ═══════════════════════════════════════════════════════════════════════════════

class MixedDataset(Dataset):
    """Dataset that loads from the mixed train/val directories."""

    def __init__(self, split: str, augment: bool = False):
        self.img_dir = MIXED_DIR / split / "images"
        self.msk_dir = MIXED_DIR / split / "masks"
        self.fnames  = sorted(os.listdir(self.img_dir))
        self.augment = augment
        self.img_tf  = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor(),
            transforms.Normalize(IMG_MEAN, IMG_STD),
        ])

    def __len__(self):
        return len(self.fnames)

    def _augment(self, img, lbl):
        if random.random() > 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            lbl = lbl.transpose(Image.FLIP_LEFT_RIGHT)
        if random.random() > 0.5:
            img = img.transpose(Image.FLIP_TOP_BOTTOM)
            lbl = lbl.transpose(Image.FLIP_TOP_BOTTOM)
        angle = random.choice([0, 90, 180, 270])
        if angle:
            img = img.rotate(angle)
            lbl = lbl.rotate(angle)
        return img, lbl

    def __getitem__(self, idx):
        fname = self.fnames[idx]
        img   = Image.open(self.img_dir / fname).convert("RGB")
        lbl   = Image.open(self.msk_dir / fname).convert("L")
        if self.augment:
            img, lbl = self._augment(img, lbl)
        return (self.img_tf(img),
                torch.from_numpy((np.array(lbl) > 0).astype(np.int64)))
                # torch.from_numpy(np.array(lbl)).long()) earlier
    


class CombinedLoss(nn.Module):
    """CE + Dice — same as original training."""
    def __init__(self, class_weights=[0.3, 0.7]):
        super().__init__()
        w = torch.tensor(class_weights, dtype=torch.float)
        self.ce   = nn.CrossEntropyLoss(weight=w)
        self.smooth = 1.0

    def _dice(self, logits, targets):
        probs  = F.softmax(logits, dim=1)[:, 1]
        inter  = (probs * targets.float()).sum()
        return 1 - (2 * inter + self.smooth) / \
               (probs.sum() + targets.float().sum() + self.smooth)

    def forward(self, logits, targets):
        self.ce.weight = self.ce.weight.to(logits.device)
        return 0.5 * self.ce(logits, targets) + 0.5 * self._dice(logits, targets)


def finetune():
    """
    Fine-tune the pretrained U-Net on the mixed dataset.
    Uses a very low learning rate to preserve existing landslide detection
    knowledge while learning to not fire on urban structures.
    """
    if not UNET_CKPT.exists():
        print(f"  [ERROR] No checkpoint at {UNET_CKPT}")
        return

    from step4_train import UNet
    device = torch.device(CFG["device"])
    print(f"\n  Fine-tuning on device: {device}")

    # Load pretrained weights
    ckpt  = torch.load(UNET_CKPT, map_location=device)
    cfg_  = ckpt.get("cfg", {})
    model = UNet(in_channels=cfg_.get("in_channels", 3),
                 num_classes=cfg_.get("num_classes", 2)).to(device)
    model.load_state_dict(ckpt["model"])
    print(f"  Loaded pretrained weights (epoch {ckpt.get('epoch','?')})")

    # Data
    train_ds = MixedDataset("train", augment=True)
    val_ds   = MixedDataset("val",   augment=False)
    train_dl = DataLoader(train_ds, batch_size=CFG["batch_size"],
                          shuffle=True,  num_workers=2, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=CFG["batch_size"],
                          shuffle=False, num_workers=2, pin_memory=True)

    print(f"  Train: {len(train_ds)} | Val: {len(val_ds)}")

    # Lower LR for fine-tuning — preserve pretrained knowledge
    criterion = CombinedLoss().to(device)
    optimizer = AdamW(model.parameters(),
                      lr=CFG["finetune_lr"],
                      weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=CFG["finetune_epochs"])

    best_iou  = 0.0

    for epoch in range(1, CFG["finetune_epochs"] + 1):
        # Train
        model.train()
        train_loss = 0.0
        for imgs, lbls in train_dl:
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), lbls)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_dl)

        # Validate
        model.eval()
        tp = fp = fn = tn = 0
        val_loss = 0.0
        with torch.no_grad():
            for imgs, lbls in val_dl:
                imgs, lbls = imgs.to(device), lbls.to(device)
                logits = model(imgs)
                val_loss += criterion(logits, lbls).item()
                preds = logits.argmax(dim=1)
                p = (preds == 1); t = (lbls == 1)
                tp += (p &  t).sum().item()
                fp += (p & ~t).sum().item()
                fn += (~p & t).sum().item()
                tn += (~p & ~t).sum().item()

        val_loss /= len(val_dl)
        iou = tp / (tp + fp + fn + 1e-8)
        f1  = 2*tp / (2*tp + fp + fn + 1e-8)
        # False positive rate — key metric for hard negative mining success
        fpr = fp / (fp + tn + 1e-8)

        scheduler.step()

        print(f"  Epoch [{epoch:02d}/{CFG['finetune_epochs']}] "
              f"Train: {train_loss:.4f} | Val: {val_loss:.4f} | "
              f"IoU: {iou:.4f} | F1: {f1:.4f} | FPR: {fpr:.4f}")

        if iou > best_iou:
            best_iou = iou
            torch.save({
                "epoch":       epoch,
                "model":       model.state_dict(),
                "optimizer":   optimizer.state_dict(),
                "val_iou":     best_iou,
                "cfg":         cfg_,
                "note":        "Fine-tuned with hard negative mining (SpaceNet urban tiles)",
            }, FINETUNED)
            print(f"    ✓ Best model saved (IoU {best_iou:.4f}) → {FINETUNED.name}")

    print(f"\n  Fine-tuning complete.")
    print(f"  Best val IoU : {best_iou:.4f}")
    print(f"  Saved to     : {FINETUNED}")
    print(f"\n  To use in dashboard: copy {FINETUNED.name} → best_model.pth")
    print(f"  OR update UNET_CKPT in step16_map_detection.py to point to {FINETUNED.name}")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Hard Negative Mining — reduce false positives in urban areas"
    )
    parser.add_argument(
        "--step",
        choices=["download", "mine", "mix", "finetune", "all"],
        default="all",
        help="Which step to run (default: all)"
    )
    args = parser.parse_args()

    print("\n  Hard Negative Mining Pipeline")
    print("  Reduces 'buildings detected as landslide' false positives\n")

    if args.step in ("download", "all"):
        print("── Step 1: SpaceNet Download ────────────────────────────────────────")
        download_spacenet()

    if args.step in ("mine", "all"):
        print("\n── Steps 2-4: Mining False Positives ───────────────────────────────")
        n = run_mining()
        if n == 0 and args.step == "all":
            print("  No hard negatives mined — stopping. Add images to data/spacenet/images/")
            return

    if args.step in ("mix", "all"):
        print("\n── Step 5: Building Mixed Dataset ──────────────────────────────────")
        build_mixed_dataset()

    if args.step in ("finetune", "all"):
        print("\n── Step 6: Fine-tuning U-Net ───────────────────────────────────────")
        finetune()

    print("\n  Pipeline complete.")
    print("  Academic note: 'Hard Negative Mining with SpaceNet urban tiles")
    print("  to reduce false positive rate in built-up areas'")


if __name__ == "__main__":
    main()
