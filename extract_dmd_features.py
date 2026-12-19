import argparse
import os
import platform
import random
import sys
import time
import warnings
from glob import glob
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
SOURCE_PATH = os.path.join(NAS_PATH, "data/dmd/raw/drowsiness")
DESTINATION_PATH = os.path.join(NAS_PATH, f"data/dmd/features_{args.window}_{args.stride}")
os.makedirs(DESTINATION_PATH, exist_ok=True)
TARGET_MODALITY = "RGB"
ORIGINAL_DIMENSIONS = (1280, 720)
TARGET_DIMENSIONS = (224, 224)
WINDOW = int(args.window)
STRIDE = int(args.stride)
CROPS = {
        "1":  (344, 164, 512, 512),
        "10": (354, 124, 512, 512),
        "13": (324, 174, 512, 512),
        "14": (344,  64, 512, 512),
        "23": (364, 144, 512, 512),
        "29": (344, 164, 512, 512),
        "33": (334, 114, 512, 512),
        "36": (364, 154, 512, 512),
        "37": (384, 114, 512, 512),
        "5":  (334, 184, 512, 512),
        "6":  (354,  84, 512, 512),
        "7":  (324, 134, 512, 512),
        "9":  (344, 164, 512, 512),
    }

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
subjects = os.listdir(SOURCE_PATH)
print(f"Found {len(subjects)} sequences in the dataset. \n")
for subject in subjects:
    t = time.time_ns()
    print(f"Processing sequence: {subject}")
    
    # Create the paths
    subject_path = os.path.join(SOURCE_PATH, subject)
    
    # Skip non-directory files
    if not os.path.isdir(subject_path):
        continue
    
    # Create the paths
    session_path = os.path.join(subject_path, "s5")
    video_path = glob(os.path.join(session_path, "*_rgb_face.mp4"))[0]
    npy_path = os.path.join(session_path, "RGB.npy")
    torch_features_path = os.path.join(DESTINATION_PATH, subject, "features.pt")
    numpy_features_path = os.path.join(DESTINATION_PATH, subject, "features.npz")
    
    # Skip existing features
    if os.path.exists(torch_features_path) and os.path.exists(numpy_features_path):
        print(f"Features already exist for sequence: {subject}. Skipping...")
        continue
    
    # Load the frames
    if os.path.exists(npy_path):
        input_frames = np.load(npy_path)
    else:
        cap = cv2.VideoCapture(video_path)
        
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"Number of frames in the video: {n_frames}")
        
        input_frames = np.zeros((n_frames, TARGET_DIMENSIONS[1], TARGET_DIMENSIONS[0], 3), dtype=np.uint8)

        x, y, w, h = CROPS[subject]
        
        for frame_idx in range(n_frames):
            ret, frame = cap.read()
            
            input_frames[frame_idx] = cv2.resize(frame[y:y + h, x:x + w], (TARGET_DIMENSIONS[0], TARGET_DIMENSIONS[1]))
            
            # cv2.imshow("Frame", input_frames[frame_idx])
            # if cv2.waitKey(1) & 0xFF == ord('q'):
            #     break

            if not ret:
                print(f"Failed to read frame {frame_idx}")
                break
            
        # Release the video capture
        # cv2.destroyAllWindows()
        cap.release()
        
        # Save the frames as a .npy file for future use
        np.save(npy_path, input_frames)
        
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
    os.makedirs(os.path.join(DESTINATION_PATH, f"{subject}"), exist_ok=True)
    torch.save(features, torch_features_path)
    np.savez(numpy_features_path, feature=features.cpu().numpy())
                
    print(f"Saved features for subject: {subject} in {(time.time_ns() - t) / 1e9} s\n")