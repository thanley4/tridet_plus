import argparse
import os
import platform
import random
import sys
import time
import warnings

import cv2
import numpy as np
import torch
from transformers import AutoConfig, AutoModel, VideoMAEImageProcessor


# Ignore warnings from Hugging Face libraries
warnings.filterwarnings("ignore", category=FutureWarning, module="huggingface_hub")
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")

if sys.platform == "win32":
    NAS_PATH = "Z:"
    BATCH_SIZE = 32
elif sys.platform == "linux":
    if platform.freedesktop_os_release().get("PRETTY_NAME") == "Ubuntu 22.04.5 LTS":
        NAS_PATH = "/nasdata1/t_hanley/"
        BATCH_SIZE = 64
    else:
        NAS_PATH = "/media/Z"
        BATCH_SIZE = 8
else:
    print(f"Unsupported platform: {sys.platform}")
    exit()

# Parse command line arguments
parser = argparse.ArgumentParser()
parser.add_argument("--stride", help="Stride", default=2)
parser.add_argument("--window", help="Window size", default=16)
args = parser.parse_args()

# Set parameters
SOURCE_PATH = os.path.join(NAS_PATH, "data/driver_monitoring/raw")
DESTINATION_PATH = os.path.join(NAS_PATH, f"data/driver_monitoring/features_{args.window}_{args.stride}")
os.makedirs(DESTINATION_PATH, exist_ok=True)
TARGET_MODALITY = "RGB"
ORIGINAL_DIMENSIONS = (512, 512)
TARGET_DIMENSIONS = (224, 224)
WINDOW = int(args.window)
STRIDE = int(args.stride)
N_RANDOM_CROPS = 2
HEAD_CROP_SCALE = 1.25

if WINDOW == 4:
    BATCH_SIZE = 512


# Choose CUDA device
cuda_device = None
for cuda_device in range(torch.cuda.device_count()):
    free_bytes, total_bytes = torch.cuda.mem_get_info(cuda_device)
    
    if free_bytes / total_bytes > 0.9:
        print(f"Using CUDA device: {cuda_device}")
        break

if cuda_device is None:
    print("No CUDA device with more than 90% free memory found. Exiting...")
    sys.exit(1)

# Load the model and processor
config = AutoConfig.from_pretrained("OpenGVLab/VideoMAEv2-giant", trust_remote_code=True)
config.model_config["num_frames"] = WINDOW
processor = VideoMAEImageProcessor.from_pretrained("OpenGVLab/VideoMAEv2-giant")
model = AutoModel.from_pretrained('OpenGVLab/VideoMAEv2-giant', config=config, trust_remote_code=True)
model = model.to(cuda_device).eval()

# Iterate through sequences
sequences = os.listdir(SOURCE_PATH)
sequences = np.random.permutation(sequences)
print(f"Found {len(sequences)} sequences in the dataset. \n")
for sequence in sequences:
    t = time.time_ns()
    print(f"Processing sequence: {sequence}")
    
    # Load the frames
    frames = None
    
    # Seed for reproducibility
    random.seed(sequence)
    
    # Load the landmarks for the sequence
    landmarks = np.load(os.path.join(SOURCE_PATH, sequence, "landmarks.npz"))["driver"]
    
    # Flip the frames
    for flip in range(2):
        
        # 4x staggered windows with random crops
        for crop in range(N_RANDOM_CROPS):
        
            # Extract relevant landmarks
            right_ear_tip_x = landmarks[:, 0, 0]
            left_ear_tip_x = landmarks[:, 1, 0]
            chin_y = landmarks[:, 15, 1]
            forehead_y = chin_y + 1.5 * (((landmarks[:, 0, 1] + landmarks[:, 1, 1]) / 2) - chin_y)
            
            # Calculate the bounding box for the head region
            x = int(min(right_ear_tip_x))
            y = int(min(forehead_y))
            w = int(max(left_ear_tip_x) - min(right_ear_tip_x))
            h = int(max(chin_y) - min(forehead_y))
        
            # Square the bounding box
            if h > w:
                diff = h - w
                x -= diff // 2
                w += diff
            elif w > h:
                diff = w - h
                y -= diff // 2
                h += diff
                
            # Scale the bounding box
            x = x - int((HEAD_CROP_SCALE - 1) * w / 2)
            y = y - int((HEAD_CROP_SCALE - 1) * h / 2)
            w = int(HEAD_CROP_SCALE * w)
            h = int(HEAD_CROP_SCALE * h)
            
            # Calculate random starting points for cropping
            x_start = random.randint(0, x)
            y_start = random.randint(0, y)
            w_final = random.randint(w + (x - x_start), ORIGINAL_DIMENSIONS[0] - min(x_start, y_start))
            h_final = w_final
            
            # Create output paths
            torch_features_path = os.path.join(DESTINATION_PATH, f"{sequence}-{flip}-{x_start}-{y_start}-{w_final}-{h_final}", "features.pt")
            numpy_features_path = os.path.join(DESTINATION_PATH, f"{sequence}-{flip}-{x_start}-{y_start}-{w_final}-{h_final}", "features.npz")
            
            # Skip existing features
            if os.path.exists(torch_features_path) and os.path.exists(numpy_features_path):
                print(f"Features already exist for sequence: {sequence}-{flip}-{x_start}-{y_start}-{w_final}-{h_final}. Skipping...")
                continue
            
            # Load the frames if not already loaded
            if frames is None:
                frames = np.load(os.path.join(SOURCE_PATH, sequence, "RGB.npy"))
                
            # Crop the frames
            cropped_frames = frames[:, y_start:y_start + h_final, x_start:x_start + w_final, :]
            resized_frames = np.zeros((len(cropped_frames), 224, 224, 3), dtype=np.uint8)
            
            # Resize the frames
            for i in range(len(cropped_frames)):
                resized_frames[i] = cv2.resize(cropped_frames[i], (224, 224))
            
            # Flip the frames
            flipped_frames = resized_frames.copy()
            if flip:
                flipped_frames = np.flip(resized_frames, axis=2)
                
            # Crop the frames
            input_frames = flipped_frames
            
            # View the first cropped frame for verification
            # cv2.imshow("Cropped Frame", input_frames[0])
            # cv2.waitKey(0)
            # cv2.destroyAllWindows()
            
            # Compute starting indices for sliding windows
            starting_indices = list(range(0, input_frames.shape[0] - WINDOW + 1, STRIDE))
            
            # Initialise the features tensor
            features = torch.zeros((0, 1408), dtype=torch.float32, device=cuda_device)
            t_features = time.time_ns()

            # Process input_frames in batches
            while len(starting_indices) > 0:
                batch = []
                for i in range(min(BATCH_SIZE, len(starting_indices))):
                    start_index = starting_indices.pop(0)
                    window = input_frames[start_index:start_index + WINDOW]
                    batch.append(list(window))
        
                # Process the batch
                inputs = processor(batch, return_tensors="pt")
                pixel_values = inputs['pixel_values'].permute(0, 2, 1, 3, 4)
                pixel_values = pixel_values.to(cuda_device)
                
                with torch.no_grad():
                    outputs = model(pixel_values)
                    
                features = torch.cat((features, outputs), dim=0)
                
            print(f"Extracted features shape: {features.shape}")
            print(f"Extracted features in {(time.time_ns() - t_features) / 1e9} s")
            
            # Unsqueeze the features
            features = features.unsqueeze(0)
            
            # Save the features
            os.makedirs(os.path.join(DESTINATION_PATH, f"{sequence}-{flip}-{x_start}-{y_start}-{w_final}-{h_final}"), exist_ok=True)
            torch.save(features, torch_features_path)
            np.savez(numpy_features_path, feature=features.cpu().numpy())
                
    print(f"Saved features for sequence: {sequence} in {(time.time_ns() - t) / 1e9} s\n")