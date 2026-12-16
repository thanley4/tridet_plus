import json
import os
import platform
import sys

import numpy as np


def find_events(array):
    events = []
    in_event = False
    start_idx = 0

    for i in range(len(array)):
        if array[i] == 1 and not in_event:
            in_event = True
            start_idx = i
        elif array[i] == 0 and in_event:
            in_event = False
            end_idx = i - 1
            events.append((start_idx, end_idx))

    if in_event:
        events.append((start_idx, len(array) - 1))

    return events


# Set paths
if sys.platform == "win32":
    NAS_PATH = "Z:/"
elif sys.platform == "linux":
    if platform.freedesktop_os_release().get("PRETTY_NAME") == "Ubuntu 22.04.5 LTS":
        NAS_PATH = "/nasdata1/t_hanley/"
    else:
        NAS_PATH = "/media/Z/"
else:
    print(f"Unsupported platform: {sys.platform}")
    exit()

FEATURES_PATH = f"{NAS_PATH}/data/driver_monitoring/cropped_features"
DATASET_PATH = f"{NAS_PATH}/data/driver_monitoring/raw"
JSON_PATH = "tridet_plus/data/driving.json"
FPS = 30
TRAIN_ASSETS = ["rian", "noah", "james", "oisin", "fionn", "liam", "tadhg", "cillian","luca", "paidi", "charlie", "daniel", "finn", "conor", "thomas", "lily", "eabha", "fiadh", "sadie", "emily", "sophie", "olivia", "croia", "eala", "mia", "isla", "ellie", "lucy", "ella", "saoirse"]
TEST_ASSETS = ["jack", "leo", "oliver", "grace", "amelia", "sophia"]


feature_sequences = os.listdir(FEATURES_PATH)
print(f"Found {len(feature_sequences)} sequences in the dataset.")

# Initialise the dataset dictionary
dataset = {
    "version": "driving-30fps",
    "database": {}
}

train_count, test_count, unseen_count = 0, 0, 0

# Iterate through each sequence and process the events
for i, sequence_features in enumerate(feature_sequences):

    h_final = int(sequence_features.split("-")[-1])
    w_final = int(sequence_features.split("-")[-2])
    y_start = int(sequence_features.split("-")[-3])
    x_start = int(sequence_features.split("-")[-4])
    flip = int(sequence_features.split("-")[-5])
    sequence = sequence_features.split(f"-{flip}-{x_start}-{y_start}-{w_final}-{h_final}")[0]

    print(f"Processing sequence: {sequence}")
    blinks = np.load(os.path.join(DATASET_PATH, sequence, "blinks.npz"))
    key = blinks.files[0]
    asset = sequence.split("_")[0]
    
    # Initialize the sequence entry in the dataset dictionary
    dataset["database"][sequence_features] = {}
    
    if asset in TRAIN_ASSETS and i < 700:
        dataset["database"][sequence_features]["subset"] = "Train"
        train_count += 1
    elif asset in TEST_ASSETS and i < 700:
        dataset["database"][sequence_features]["subset"] = "Test"
        test_count += 1
    else:
        dataset["database"][sequence_features]["subset"] = "Unseen"
        unseen_count += 1
        
    dataset["database"][sequence_features]["fps"] = FPS 
    dataset["database"][sequence_features]["duration"] = int(blinks[key].shape[0] / FPS)
    dataset["database"][sequence_features]["annotations"] = []
    
    # Classes: 0 = blink, 1 = fidgeting, 2 = yawning, 3 = fixation, 4 = microsleep, 5 = head_nod
    # Store the blink events in the dataset dictionary
    blinks = np.load(os.path.join(DATASET_PATH, sequence, "blinks.npz"))[key]
    blink_events = find_events(blinks)
    for start, end in blink_events:
        dataset["database"][sequence_features]["annotations"].append({
            "label": "blink",
            "segment": [start / FPS, end / FPS],
            "label_id": 0
        })
    
    # Store the fidgeting events in the dataset dictionary
    fidgeting = np.load(os.path.join(DATASET_PATH, sequence, "fidgeting.npz"))[key]
    fidget_events = find_events(fidgeting)
    for start, end in fidget_events:
        dataset["database"][sequence_features]["annotations"].append({
            "label": "fidgeting",
            "segment": [start / FPS, end / FPS],
            "label_id": 1
        })
        
    # Store the yawning events in the dataset dictionary
    yawns = np.load(os.path.join(DATASET_PATH, sequence, "yawns.npz"))[key]
    yawn_events = find_events(yawns)
    for start, end in yawn_events:
        dataset["database"][sequence_features]["annotations"].append({
            "label": "yawn",
            "segment": [start / FPS, end / FPS],
            "label_id": 2
        })
    
    # # Store the gaze fixation events in the dataset dictionary
    # gaze_fixations = np.load(os.path.join(DATASET_PATH, sequence, "gaze_fixations.npz"))[key]
    # fixation_events = find_events(gaze_fixations)
    # for start, end in fixation_events:
    #     dataset["database"][sequence_features]["annotations"].append({
    #         "label": "fixation",
    #         "segment": [start / FPS, end / FPS],
    #         "label_id": 3
    #     })
    
    # # Store the microsleep events in the dataset dictionary
    # microsleeps = np.load(os.path.join(DATASET_PATH, sequence, "microsleeps.npz"))[key]
    # microsleep_events = find_events(microsleeps)
    # for start, end in microsleep_events:
    #     dataset["database"][sequence_features]["annotations"].append({
    #         "label": "microsleep",
    #         "segment": [start / FPS, end / FPS],
    #         "label_id": 4
    #     })
    
    # # Store the head nod events in the dataset dictionary
    # head_nods = np.load(os.path.join(DATASET_PATH, sequence, "head_nods.npz"))[key]
    # head_nod_events = find_events(head_nods)
    # for start, end in head_nod_events:
    #     dataset["database"][sequence_features]["annotations"].append({
    #         "label": "head_nod",
    #         "segment": [start / FPS, end / FPS],
    #         "label_id": 5
    #     })
    
# Save the dataset as a JSON file
with open(JSON_PATH, "w") as f:
    json.dump(dataset, f, indent=4)
    
print(f"\nDataset creation complete. Train: {train_count} ({train_count / (train_count + test_count + unseen_count) * 100:.2f}%), Test: {test_count} ({test_count / (train_count + test_count + unseen_count) * 100:.2f}%), Unseen: {unseen_count} ({unseen_count / (train_count + test_count + unseen_count) * 100:.2f}%)")