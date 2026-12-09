import json
import numpy as np
import cv2
import matplotlib.pyplot as plt


# Load the driving JSON file
with open("tridet_plus/data/dmd.json", "r") as f:
    dataset = json.load(f)
    
print(f"Loaded dataset with {len(dataset['database'])} sequences.")

subjects = list(dataset["database"].keys())
# augmented_sequence_names = np.random.permutation(augmented_sequence_names)

for subject in subjects:
    
    # Extract info
    sequence_data = dataset["database"][subject]
    
    # Load the feature
    frames = np.load(f"Z:/data/dmd/raw/drowsiness/{subject}/s5/RGB.npy")
    features = np.load(f"Z:/data/dmd/features_augmented_cropped/{subject}/features.npz")["feature"][0]
    features_indices = np.linspace(15, len(frames) - 1, len(features), dtype=int)
    
    # Load annotations
    blink_frames = np.zeros(len(frames), dtype=np.uint8)
    fidgeting_frames = np.zeros(len(frames), dtype=np.uint8)
    yawn_frames = np.zeros(len(frames), dtype=np.uint8)
    for annotation in sequence_data["annotations"]:
        
        if annotation["label"] == "blink":
            print(f"Blink annotation: {annotation['segment']}")
            start_frame = int(annotation["segment"][0] / (1/30))  # Convert seconds to frames
            end_frame = int(annotation["segment"][1] / (1/30))  # Convert seconds to frames
            blink_frames[start_frame:end_frame + 1] = 1
        if annotation["label"] == "fidgeting":
            print(f"Fidgeting annotation: {annotation['segment']}")
            start_frame = int(annotation["segment"][0] / (1/30))  # Convert seconds to frames
            end_frame = int(annotation["segment"][1] / (1/30))  # Convert seconds to frames
            fidgeting_frames[start_frame:end_frame + 1] = 1
        if annotation["label"] == "yawn":
            print(f"Yawn annotation: {annotation['segment']}")
            start_frame = int(annotation["segment"][0] / (1/30))  # Convert seconds to frames
            end_frame = int(annotation["segment"][1] / (1/30))  # Convert seconds to frames
            yawn_frames[start_frame:end_frame + 1] = 1
    
    # Create 2 subplots: one for the feature and one for the blink events one on top of other. Share the same x axis
    figure, (feature_ax, events_ax) = plt.subplots(2, 1, figsize=(15, 10), sharex=True)
    feature_ax.plot(features_indices, features)
    feature_ax.set_title(f"Feature for {subject}")
    feature_ax.set_ylabel("Feature Value")

    events_ax.plot(blink_frames, label="Blink")
    events_ax.plot(fidgeting_frames, label="Fidgeting")
    events_ax.plot(yawn_frames, label="Yawn")
    events_ax.set_title("Blink Events")
    events_ax.set_xlabel("Frame")
    events_ax.set_ylabel("Blink")
    events_ax.legend()

    plt.show()