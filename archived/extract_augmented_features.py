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
processor = VideoMAEImageProcessor.from_pretrained("OpenGVLab/VideoMAEv2-giant")
model = AutoModel.from_pretrained('OpenGVLab/VideoMAEv2-giant', config=config, trust_remote_code=True)
model = model.to(cuda_device).eval()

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

# Set parameters
SOURCE_PATH = os.path.join(NAS_PATH, "data/driver_monitoring/raw")
DESTINATION_PATH = os.path.join(NAS_PATH, "data/driver_monitoring/features_augmented")
TARGET_MODALITY = "RGB"
ORIGINAL_DIMENSIONS = (512, 512)
TARGET_DIMENSIONS = (224, 224)
WINDOW = 16
STRIDE = 2
N_RANDOM_CROPS = 1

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
    
    # Flip the frames
    for flip in range(2):
        
        # 4x staggered windows with random crops
        for crop in range(N_RANDOM_CROPS):
            
            # Random offsets for cropping
            x_offset = random.randint(-32, 32)
            y_offset = random.randint(-32, 32)
            
            # Calculate starting indices for cropping
            y_start = ((ORIGINAL_DIMENSIONS[1] - TARGET_DIMENSIONS[1]) // 2) + y_offset
            x_start = ((ORIGINAL_DIMENSIONS[0] - TARGET_DIMENSIONS[0]) // 2) + x_offset
            
            # Create output paths
            torch_features_path = os.path.join(DESTINATION_PATH, f"{sequence}-{flip}-{x_start}-{y_start}", "features.pt")
            numpy_features_path = os.path.join(DESTINATION_PATH, f"{sequence}-{flip}-{x_start}-{y_start}", "features.npz")
            
            # Skip existing features
            if os.path.exists(torch_features_path) and os.path.exists(numpy_features_path):
                print(f"Features already exist for sequence: {sequence}-{flip}-{x_start}-{y_start}. Skipping...")
                continue
            
            # Load the frames if not already loaded
            if frames is None:
                frames = np.load(os.path.join(SOURCE_PATH, sequence, "RGB.npy"))
            
            # Flip the frames
            flipped_frames = frames.copy()
            if flip:
                flipped_frames = np.flip(frames, axis=2)
                
            # Crop the frames
            input_frames = flipped_frames[:, y_start:y_start + TARGET_DIMENSIONS[1], x_start:x_start + TARGET_DIMENSIONS[0], :]
            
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
            os.makedirs(os.path.join(DESTINATION_PATH, f"{sequence}-{flip}-{x_start}-{y_start}"), exist_ok=True)
            torch.save(features, torch_features_path)
            np.savez(numpy_features_path, feature=features.cpu().numpy())
                
    print(f"Saved features for sequence: {sequence} in {(time.time_ns() - t) / 1e9} s\n")