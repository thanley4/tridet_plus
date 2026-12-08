import numpy as np
import os
import random
from glob import glob
import json


DATASET_PATH = "Z:/data/dmd/raw/drowsiness"
JSON_PATH = "C:/phd/tridet_plus/data/dmd.json"
FPS = 30


def load_dmd_drowsiness_annotations(dataset, subject, annotations_path):
    
    # Extract openlabel annotations
    with open(annotations_path, "r") as f:
        data = json.load(f)
    openlabel = data["openlabel"]

    # Add subject information to the dataset
    dataset["database"][subject] = {}
    dataset["database"][subject]["subset"] = "Real"
    dataset["database"][subject]["fps"] = FPS
    dataset["database"][subject]["duration"] = (openlabel.get("objects", {})["0"]["frame_intervals"][0]["frame_end"] + 1) / FPS
    dataset["database"][subject]["annotations"] = []

    # Iterate through the actions
    actions = openlabel.get("actions", {})
    for action_id, action in actions.items():
        
        # Skip irrelevant actions
        if int(action_id) not in [4, 5, 6]:
            continue
        
        # Assign labels and label_ids
        if int(action_id) == 4:
            label = "blink"
            label_id = 0
        elif int(action_id) == 5:
            label = "yawn"  
            label_id = 1
        elif int(action_id) == 6:
            label = "fidgeting"
            label_id = 2
        
        # Extract intervals for the actions
        intervals = action.get("frame_intervals", [])
        
        # Add annotations to the dataset
        for interval in intervals:
            start = interval["frame_start"]
            end = interval["frame_end"]

            dataset["database"][subject]["annotations"].append({
                "label": label,
                "segment": [start, end],
                "label_id": label_id
            })
            
            # Add yawn and fidgeting for yawning with hand covering mouth
            if int(action_id) == 6:
                dataset["database"][subject]["annotations"].append({
                    "label": "yawn",
                    "segment": [start, end],
                    "label_id": 1
                })
                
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