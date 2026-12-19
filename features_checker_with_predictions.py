#!/usr/bin/env python
"""
Visual feature / ground-truth / TriDet prediction checker.

Uses the numerically last epoch_XXX.pth.tar checkpoint only. No metrics are
computed: this is purely for visual inspection.

Run from the TriDet repo root after setting the globals below:
    python features_checker_with_predictions.py

Dataset, feature, config, checkpoint, split, and inference settings are kept as
editable globals near the top of the file.
"""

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
DATASET_JSON = "/home/t_hanley/phd/tridet_plus/data/driving.json"
FEATURE_ROOT = "/nasdata1/t_hanley/data/driver_monitoring/features_augmented_cropped"

# Model / checkpoint settings
CONFIG = "/home/t_hanley/phd/tridet_plus/configs/driving.yaml"
CKPT_DIR = "/home/t_hanley/phd/tridet_plus/ckpt/driving_pretrain_noiseless_100_cropped"
SPLIT = "unseen"                 # "train", "test", or "unseen"
USE_EMA = True                 # False uses raw state_dict weights
SCORE_THRESHOLD = 0.30         # visual prediction confidence threshold
PLOT_DIRNAME = "feature_plots"  # saved under CKPT_DIR/<PLOT_DIRNAME>/<SPLIT>/

# Plot / video settings
FPS = 30.0
NUM_FRAMES = 1800
FEATURE_INDICES = np.linspace(15, 1799, 893, dtype=int)

# Keep the same classes/order as the annotation checker.
DISPLAY_CLASSES = [
    "blink",
    "fidgeting",
    "yawn",
    # "fixation",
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
    # Use the same global paths for inference as for the visual checker.
    # This avoids silently falling back to stale paths stored in the YAML config.
    dataset_cfg = dict(cfg["dataset"])
    dataset_cfg["feat_folder"] = FEATURE_ROOT
    dataset_cfg["json_file"] = DATASET_JSON

    if not os.path.isdir(dataset_cfg["feat_folder"]):
        raise SystemExit(
            f"Feature folder does not exist: {dataset_cfg['feat_folder']}"
        )
    if not os.path.isfile(dataset_cfg["json_file"]):
        raise SystemExit(
            f"Dataset JSON does not exist: {dataset_cfg['json_file']}"
        )

    print(
        f"Loading dataset from {dataset_cfg['feat_folder']} "
        f"and {dataset_cfg['json_file']}..."
    )
    ds = make_dataset(
        cfg["dataset_name"], False, cfg[split_key], **dataset_cfg
    )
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


SPLIT_KEYS = {
    "train": "train_split",
    "test": "val_split",
    "unseen": "unseen_split",
}


def collect_split_predictions(cfg, model, split, score_threshold):
    """Run inference only for the requested logical split."""
    split_key = SPLIT_KEYS[split]
    if split_key not in cfg:
        raise SystemExit(
            f"Requested split '{split}', but config has no '{split_key}' entry."
        )

    ds, loader = build_loader(cfg, split_key)
    label_names = reverse_label_map(ds)
    predictions = collect_predictions(loader, model, label_names, score_threshold)
    print(
        f"Collected predictions for {len(predictions)} videos from "
        f"{split} ({split_key})."
    )
    return predictions


def sequence_in_split(sequence_data, cfg, split):
    """
    Decide whether a driving.json entry belongs to the requested split.

    ActivityNet-style JSON stores the membership in ``subset``. The config split
    entry may be a string (e.g. ``training``) or a list of subset names. If a
    JSON entry has no subset field, keep it as a fallback; prediction lookup will
    still determine whether the selected split produced model output for it.
    """
    subset = sequence_data.get("subset")
    if subset is None:
        return True

    configured = cfg[SPLIT_KEYS[split]]
    if isinstance(configured, str):
        configured = [configured]
    return str(subset) in {str(x) for x in configured}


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
    if SPLIT not in SPLIT_KEYS:
        raise SystemExit(
            f"Invalid SPLIT={SPLIT!r}. Expected one of: {', '.join(SPLIT_KEYS)}"
        )

    cfg = load_config(CONFIG)

    # Deterministic inference setup, matching the evaluation script.
    cudnn.benchmark = False
    cudnn.deterministic = True
    fix_random_seed(0, include_cuda=True)

    checkpoint = find_last_checkpoint(CKPT_DIR)
    print(f"Using last checkpoint: {checkpoint} (epoch {epoch_of(checkpoint)})")

    model = make_meta_arch(cfg["model_name"], **cfg["model"])
    model = nn.DataParallel(model, device_ids=cfg["devices"])
    weight_key = load_weights(model, checkpoint, use_ema=USE_EMA)
    print(f"Loaded weights from '{weight_key}'.")

    # Inference is performed once for the requested split. Plotting below simply
    # looks up each video's already-computed output.
    all_predictions = collect_split_predictions(
        cfg, model, SPLIT, SCORE_THRESHOLD
    )
    print(
        f"Predictions available for {len(all_predictions)} unique videos "
        f"in the {SPLIT} split."
    )

    with open(DATASET_JSON, "r") as f:
        dataset = json.load(f)

    print(f"Loaded dataset with {len(dataset['database'])} sequences.")

    # The loader is the source of truth for split membership. collect_predictions()
    # creates an entry for every video returned by that loader, even if no
    # detections survive SCORE_THRESHOLD, so filtering by these IDs preserves
    # zero-detection videos and avoids relying on JSON ``subset`` naming.
    augmented_sequence_names = [
        name
        for name in dataset["database"]
        if get_video_predictions(all_predictions, name) is not None
    ]

    augmented_sequence_names = np.random.permutation(augmented_sequence_names)
    print(f"Showing {len(augmented_sequence_names)} sequences from split: {SPLIT}")

    plot_dir = os.path.join(CKPT_DIR, PLOT_DIRNAME, SPLIT)
    os.makedirs(plot_dir, exist_ok=True)
    print(f"Saving plots to {plot_dir}")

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
        feature_ax.set_title(
            f"Feature for {augmented_sequence_name} [{SPLIT} split]"
        )
        feature_ax.set_ylabel("Feature Value")
        feature_ax.grid(alpha=0.2)

        plot_tracks(gt_ax, gt_tracks, "Ground-truth annotations")
        plot_tracks(
            pred_ax,
            pred_tracks,
            f"Model predictions - epoch {epoch_of(checkpoint)} "
            f"(score >= {SCORE_THRESHOLD:g})",
        )

        pred_ax.set_xlabel("Frame")
        pred_ax.set_xlim(0, NUM_FRAMES - 1)

        figure.tight_layout()

        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", augmented_sequence_name)
        plot_path = os.path.join(plot_dir, f"{safe_name}.png")
        figure.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close(figure)
        print(f"Saved {plot_path}")


if __name__ == "__main__":
    main()
