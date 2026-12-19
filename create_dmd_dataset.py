import numpy as np
import os
import random
from glob import glob
import json



DATASET_PATH = "/nasdata1/t_hanley/data/dmd/raw/drowsiness"
JSON_PATH = "/home/t_hanley/phd/tridet_plus/data/dmd.json"
FPS = 30

# TRAIN_SUBJECTS = [1, 5, 6, 7, 9, 10, 13, 14, 23]
# TEST_SUBJECTS = [29, 33, 36]
# UNSEEN_SUBJECTS = [37]

TRAIN_SUBJECTS = []
TEST_SUBJECTS = []
UNSEEN_SUBJECTS = [1, 5, 6, 7, 9, 10, 13, 14, 23, 29, 33, 36, 37]


def load_dmd_drowsiness_annotations(dataset, subject, annotations_path):
    
    # Extract openlabel annotations
    with open(annotations_path, "r") as f:
        data = json.load(f)
    openlabel = data["openlabel"]

    # Add subject information to the dataset
    dataset["database"][subject] = {}
    # dataset["database"][subject]["subset"] = "Real"
    if int(subject) in TRAIN_SUBJECTS:
        dataset["database"][subject]["subset"] = "Train"
    elif int(subject) in TEST_SUBJECTS:
        dataset["database"][subject]["subset"] = "Test"
    elif int(subject) in UNSEEN_SUBJECTS:
        dataset["database"][subject]["subset"] = "Unseen"
    dataset["database"][subject]["fps"] = FPS
    dataset["database"][subject]["duration"] = (openlabel.get("objects", {})["0"]["frame_intervals"][0]["frame_end"] + 1) / FPS
    dataset["database"][subject]["annotations"] = []

    blinks = 0
    yawns = 0
    fidgetings = 0

    # Iterate through the actions
    actions = openlabel.get("actions", {})
    for action_id, action in actions.items():
        
        # Skip irrelevant actions
        if action['type'] not in ["blinks/blinking", "yawning/Yawning without hand", "yawning/Yawning with hand"]:
            continue
        
        # Assign labels and label_ids
        if action['type'] == "blinks/blinking":
            label = "blink"
            label_id = 0
        elif action['type'] == "yawning/Yawning without hand":
            label = "yawn"  
            label_id = 1
        elif action['type'] == "yawning/Yawning with hand":
            label = "fidgeting"
            label_id = 2

        # Extract intervals for the actions
        intervals = action.get("frame_intervals", [])
        
        # Add annotations to the dataset
        for interval in intervals:
            start = interval["frame_start"]
            end = interval["frame_end"]
            
            if action['type'] == "blinks/blinking":
                blinks += 1
            if action['type'] == "yawning/Yawning without hand":
                yawns += 1
            if action['type'] == "yawning/Yawning with hand":
                fidgetings += 1

            dataset["database"][subject]["annotations"].append({
                "label": label,
                "segment": [start / FPS, end / FPS],
                "label_id": label_id
            })
            
            # Add yawn and fidgeting for yawning with hand covering mouth
            if action['type'] == "yawning/Yawning with hand":
                dataset["database"][subject]["annotations"].append({
                    "label": "yawn",
                    "segment": [start / FPS, end / FPS],
                    "label_id": 1
                })
                yawns += 1
                
    print(f"Subject: {subject}, Blinks: {blinks}, Yawns: {yawns}, Fidgetings: {fidgetings}")
    return dataset


if __name__ == "__main__":

    dataset = {
        "version": "dmd-30fps",
        "database": {}
    }

    # Iterate through subjects in the dataset
    subjects = os.listdir(DATASET_PATH)
    for subject in subjects:
        subject_path = os.path.join(DATASET_PATH, subject)
        
        # Skip non-directory files
        if not os.path.isdir(subject_path):
            continue
        
        session_path = os.path.join(subject_path, "s5")
        
        # Process the subject's directory
        print(f"Processing subject: {subject}")
        
        # Find the annotations file
        annotations_path = glob(os.path.join(session_path, "*_rgb_ann_drowsiness.json"))[0]
        
        # Load the annotations
        dataset = load_dmd_drowsiness_annotations(dataset, subject, annotations_path)

    # Save the dataset as a JSON file
    with open(JSON_PATH, "w") as f:
        json.dump(dataset, f, indent=4)