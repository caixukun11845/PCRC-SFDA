"""Evaluate a fixed AMOS checkpoint: batch 1, three-slice stride 1, no postprocessing."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from cmf_dataset import CMFValidDataset
from metrics import calc_multi_dice, calc_multi_assd
from project_config import TEST_DIR, TEST_CHECKPOINT, OUTPUT_DIR
from Seg_E import SEG_E
from Seg_D import SEG_D


@torch.no_grad()
def infer_volume(encoder, decoder, image):
    """Average overlapping softmax probabilities before the final argmax."""
    if image.shape[0] != 1 or image.shape[1] < 3:
        raise ValueError("Expected [1, depth>=3, 240, 320].")
    if tuple(image.shape[-2:]) != (240, 320):
        raise ValueError("This AMOS model expects 240 x 320 images.")
    depth = image.shape[1]
    probabilities = torch.zeros(1, 14, depth, 240, 320, device=image.device)
    counts = torch.zeros(1, depth, device=image.device)
    for start in range(depth - 2):
        # SEG_D in eval mode with batch size 1 already returns softmax probabilities.
        probabilities[:, :, start : start + 3] += decoder(
            encoder(image[:, start : start + 3])
        )
        counts[:, start : start + 3] += 1
    for index in range(depth):
        probabilities[0, :, index] /= counts[0, index]
    return probabilities.argmax(dim=1)


def summarize(dice, assd):
    valid = np.isfinite(assd) & (assd < 100000)
    filtered = np.where(valid, assd, np.nan)
    counts = valid.sum(axis=1)
    patient_assd = np.divide(
        np.nansum(filtered, axis=1),
        counts,
        out=np.full(len(counts), np.nan),
        where=counts > 0,
    )
    patient_dice = dice.mean(axis=1)
    class_counts = valid.sum(axis=0)
    class_assd = np.divide(
        np.nansum(filtered, axis=0),
        class_counts,
        out=np.full(assd.shape[1], np.nan),
        where=class_counts > 0,
    )
    finite_patients = patient_assd[np.isfinite(patient_assd)]
    return {
        "patients": len(dice),
        "foreground_classes": 13,
        "aggregation": "patient foreground macro mean; population std (ddof=0)",
        "DSC": {
            "mean": float(patient_dice.mean()),
            "std": float(patient_dice.std()),
            "per_class_mean": dice.mean(axis=0).tolist(),
        },
        "ASSD": {
            "mean": float(finite_patients.mean()) if len(finite_patients) else None,
            "std": float(finite_patients.std()) if len(finite_patients) else None,
            "per_class_mean": [
                float(v) if np.isfinite(v) else None for v in class_assd
            ],
            "units": "voxels",
            "excluded_raw_entries": int((~valid).sum()),
            "excluded_patients": int((counts == 0).sum()),
            "summary_filter": "exclude nonfinite or >=100000; raw arrays unchanged",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=TEST_CHECKPOINT)
    parser.add_argument("--data-root", type=Path, default=TEST_DIR)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR / "test" / datetime.now().strftime("%Y%m%d_%H%M%S"),
    )
    args = parser.parse_args()
    if any(
        (args.output_dir / name).exists()
        for name in ("dice.npy", "assd.npy", "summary.json")
    ):
        raise FileExistsError(
            "Evaluation outputs already exist; choose a fresh output directory."
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder, decoder = SEG_E(3, 32).to(device), SEG_D(256, 256).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    encoder.load_state_dict(checkpoint["encoder"])
    decoder.load_state_dict(checkpoint["decoder"])
    encoder.eval()
    decoder.eval()
    loader = DataLoader(
        CMFValidDataset(args.data_root, "ct"),
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )
    dice, assd = [], []
    for batch in tqdm(loader, desc="TEST"):
        prediction = infer_volume(encoder, decoder, batch["ct"].to(device))[0]
        target = batch["ct_seg"][0].to(device)
        dice.append(calc_multi_dice(prediction, target, 14))
        assd.append(calc_multi_assd(prediction.cpu().numpy(), target.cpu().numpy(), 14))
    if not dice:
        raise ValueError("The test dataset contains no patients.")
    dice, assd = np.asarray(dice, dtype=np.float64), np.asarray(assd, dtype=np.float64)
    result = summarize(dice, assd)
    result.update(
        checkpoint=str(args.checkpoint.resolve()),
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        inference="batch1; three-slice stride1; mean overlapping probabilities; argmax; no augmentation/postprocessing",
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / "dice.npy", dice)
    np.save(args.output_dir / "assd.npy", assd)
    (args.output_dir / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    print(f"Results: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
