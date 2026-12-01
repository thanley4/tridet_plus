#!/usr/bin/env python
"""
Visual feature / ground-truth / TriDet prediction checker.

Uses the numerically last epoch_XXX.pth.tar checkpoint only. No metrics are
computed: this is purely for visual inspection.

Run from the TriDet repo root, for example:
    python features_checker_with_predictions.py configs/driving.yaml ckpt/driving_run

The existing dataset JSON and feature paths are intentionally kept hard-coded.
"""

import argparse
import glob
import json
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn

from libs.core import load_config
from libs.datasets import make_dataset, make_data_loader
from libs.modeling import make_meta_arch
from libs.utils import fix_random_seed


# -----------------------------------------------------------------------------
# Existing checker paths/settings
# -----------------------------------------------------------------------------
DATASET_JSON = "C:/phd/tridet_plus/data/driving.json"
FEATURE_ROOT = "Z:/data/driver_monitoring/features_augmented"
FPS = 30.0
NUM_FRAMES = 1800
FEATURE_INDICES = np.linspace(15, 1799, 893, dtype=int)

# Visual filtering only; model-side test_cfg filtering/NMS has already happened.
SCORE_THRESHOLD = 0.30

# Keep the same classes/order as the annotation checker.
DISPLAY_CLASSES = [
    "blink",
    "fidgeting",
    "yawn",
    "fixation",
    "microsleep",
    "head_nod",
]

# The old checker had fixation disabled. Keep that behavior for GT by default.
INCLUDE_FIXATION_GT = False


# -----------------------------------------------------------------------------
# Checkpoint/model helpers
# -----------------------------------------------------------------------------
def epoch_of(path):
    match = re.search(r"epoch_(\d+)", os.path.basename(path))
    return int(match.group(1)) if match else -1


def find_last_checkpoint(ckpt_dir):
    checkpoints = glob.glob(os.path.join(ckpt_dir, "epoch_*.pth.tar"))
    checkpoints = [p for p in checkpoints if epoch_of(p) >= 0]
    if not checkpoints:
        raise SystemExit(f"No epoch_*.pth.tar found in {ckpt_dir}")
    return max(checkpoints, key=epoch_of)


def load_weights(model, ckpt_path, use_ema=True):
    ckpt = torch.load(
        ckpt_path,
        map_location=lambda storage, loc: storage.cuda(torch.cuda.current_device()),
    )
    key = "state_dict_ema" if use_ema and "state_dict_ema" in ckpt else "state_dict"
    model.load_state_dict(ckpt[key])
    return key


def build_loader(cfg, split_key):
    ds = make_dataset(cfg["dataset_name"], False, cfg[split_key], **cfg["dataset"])
    loader = make_data_loader(ds, False, None, 1, cfg["loader"]["num_workers"])
    return ds, loader


def reverse_label_map(ds):
    """Best-effort conversion from model class index -> driving label string."""
    label_dict = getattr(ds, "label_dict", None)
    if isinstance(label_dict, dict):
        # Common TriDet/ActionFormer form: {"blink": 0, ...}
        if label_dict and all(isinstance(v, (int, np.integer)) for v in label_dict.values()):
            return {int(v): str(k) for k, v in label_dict.items()}

        # Also tolerate {0: "blink", ...}
        result = {}
        for k, v in label_dict.items():
            try:
                result[int(k)] = str(v)
            except (TypeError, ValueError):
                pass
        if result:
            return result

    # Fallback used only if the dataset class does not expose a label dictionary.
    return {i: name for i, name in enumerate(DISPLAY_CLASSES)}


@torch.no_grad()
def collect_predictions(loader, model, label_names, score_threshold):
    """
    Run one loader and return:
      video_id -> list of {start, end, label, score}

    TriDet outputs segment start/end in seconds, matching ActivityNet-format JSON.
    """
    model.eval()
    predictions = {}

    for video_list in loader:
        outputs = model(video_list)
        for out in outputs:
            video_id = str(out["video_id"])
            segments = out["segments"].detach().cpu().numpy()
            labels = out["labels"].detach().cpu().numpy()
            scores = out["scores"].detach().cpu().numpy()

            rows = predictions.setdefault(video_id, [])
            for segment, label, score in zip(segments, labels, scores):
                score = float(score)
                if score < score_threshold:
                    continue
                label_idx = int(label)
                rows.append(
                    {
                        "start": float(segment[0]),
                        "end": float(segment[1]),
                        "label": label_names.get(label_idx, f"class_{label_idx}"),
                        "score": score,
                    }
                )

    return predictions


def collect_all_split_predictions(cfg, model, score_threshold):
    """
    Search every configured split so the randomly selected plotted sequence can
    be found regardless of whether it belongs to train/val/unseen.
    """
    split_keys = ("train_split", "val_split", "unseen_split")
    all_predictions = {}
    label_names = None

    for split_key in split_keys:
        if split_key not in cfg:
            continue

        ds, loader = build_loader(cfg, split_key)
        if label_names is None:
            label_names = reverse_label_map(ds)

        split_predictions = collect_predictions(
            loader, model, label_names, score_threshold
        )

        # Video IDs should belong to only one split. If a config repeats a video,
        # keeping the later copy is harmless for this visual checker.
        all_predictions.update(split_predictions)
        print(
            f"Collected predictions for {len(split_predictions)} videos "
            f"from {split_key}."
        )

    return all_predictions


# -----------------------------------------------------------------------------
# Plotting helpers
# -----------------------------------------------------------------------------
def empty_tracks():
    return {
        label: np.zeros(NUM_FRAMES, dtype=np.uint8)
        for label in DISPLAY_CLASSES
    }


def seconds_to_frame(seconds):
    return int(round(float(seconds) * FPS))


def annotation_tracks(sequence_data):
    tracks = empty_tracks()

    for annotation in sequence_data.get("annotations", []):
        label = annotation["label"]
        if label not in tracks:
            continue
        if label == "fixation" and not INCLUDE_FIXATION_GT:
            continue

        start_frame = max(0, seconds_to_frame(annotation["segment"][0]))
        end_frame = min(NUM_FRAMES - 1, seconds_to_frame(annotation["segment"][1]))
        if end_frame >= start_frame:
            tracks[label][start_frame : end_frame + 1] = 1

    return tracks


def prediction_tracks(predictions):
    tracks = empty_tracks()

    for pred in predictions:
        label = pred["label"]
        if label not in tracks:
            continue

        start_frame = max(0, seconds_to_frame(pred["start"]))
        end_frame = min(NUM_FRAMES - 1, seconds_to_frame(pred["end"]))
        if end_frame >= start_frame:
            tracks[label][start_frame : end_frame + 1] = 1

    return tracks


def plot_tracks(ax, tracks, title):
    display_names = {
        "blink": "Blink",
        "fidgeting": "Fidgeting",
        "yawn": "Yawn",
        "fixation": "Gaze Fixation",
        "microsleep": "Microsleep",
        "head_nod": "Head Nod",
    }

    for label in DISPLAY_CLASSES:
        ax.plot(tracks[label], label=display_names[label])

    ax.set_title(title)
    ax.set_ylabel("Event")
    ax.set_ylim(-0.05, 1.15)
    ax.legend(loc="upper right", ncol=3)
    ax.grid(alpha=0.2)


def candidate_video_ids(augmented_sequence_name):
    """Tolerate common ID formatting differences without changing the JSON key."""
    candidates = [augmented_sequence_name]
    candidates.append(os.path.splitext(augmented_sequence_name)[0])
    return list(dict.fromkeys(candidates))


def get_video_predictions(all_predictions, augmented_sequence_name):
    for video_id in candidate_video_ids(augmented_sequence_name):
        if video_id in all_predictions:
            return all_predictions[video_id]
    return None


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Inspect features, GT annotations, and last-epoch TriDet predictions"
    )
    parser.add_argument("config", type=str, help="YAML config used for training")
    parser.add_argument("ckpt_dir", type=str, help="folder containing epoch_*.pth.tar")
    parser.add_argument(
        "--no_ema",
        action="store_true",
        help="use raw state_dict instead of state_dict_ema when EMA is available",
    )
    parser.add_argument(
        "--score_threshold",
        type=float,
        default=SCORE_THRESHOLD,
        help=f"prediction confidence threshold (default: {SCORE_THRESHOLD})",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)

    # Deterministic inference setup, matching the evaluation script.
    cudnn.benchmark = False
    cudnn.deterministic = True
    fix_random_seed(0, include_cuda=True)

    checkpoint = find_last_checkpoint(args.ckpt_dir)
    print(f"Using last checkpoint: {checkpoint} (epoch {epoch_of(checkpoint)})")

    model = make_meta_arch(cfg["model_name"], **cfg["model"])
    model = nn.DataParallel(model, device_ids=cfg["devices"])
    weight_key = load_weights(model, checkpoint, use_ema=not args.no_ema)
    print(f"Loaded weights from '{weight_key}'.")

    # Inference is performed once. Plotting below simply looks up each video's
    # already-computed output, so advancing through figures does not re-run model.
    all_predictions = collect_all_split_predictions(
        cfg, model, args.score_threshold
    )
    print(f"Predictions available for {len(all_predictions)} unique videos.")

    with open(DATASET_JSON, "r") as f:
        dataset = json.load(f)

    print(f"Loaded dataset with {len(dataset['database'])} sequences.")

    augmented_sequence_names = list(dataset["database"].keys())
    augmented_sequence_names = np.random.permutation(augmented_sequence_names)

    for augmented_sequence_name in augmented_sequence_names:
        sequence_data = dataset["database"][augmented_sequence_name]

        feature_path = os.path.join(
            FEATURE_ROOT, augmented_sequence_name, "features.npz"
        )
        features = np.load(feature_path)["feature"][0]

        gt_tracks = annotation_tracks(sequence_data)
        video_predictions = get_video_predictions(
            all_predictions, augmented_sequence_name
        )

        if video_predictions is None:
            print(
                f"WARNING: no model output found for '{augmented_sequence_name}'. "
                "Showing an empty prediction panel."
            )
            video_predictions = []

        pred_tracks = prediction_tracks(video_predictions)

        figure, (feature_ax, gt_ax, pred_ax) = plt.subplots(
            3,
            1,
            figsize=(15, 13),
            sharex=True,
            gridspec_kw={"height_ratios": [1.4, 1.0, 1.0]},
        )

        feature_ax.plot(FEATURE_INDICES, features)
        feature_ax.set_title(f"Feature for {augmented_sequence_name}")
        feature_ax.set_ylabel("Feature Value")
        feature_ax.grid(alpha=0.2)

        plot_tracks(gt_ax, gt_tracks, "Ground-truth annotations")
        plot_tracks(
            pred_ax,
            pred_tracks,
            f"Model predictions - epoch {epoch_of(checkpoint)} "
            f"(score >= {args.score_threshold:g})",
        )

        pred_ax.set_xlabel("Frame")
        pred_ax.set_xlim(0, NUM_FRAMES - 1)

        figure.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
