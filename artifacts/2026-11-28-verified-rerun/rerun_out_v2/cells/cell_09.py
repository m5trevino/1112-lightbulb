import os
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
import librosa
import matplotlib.pyplot as plt
# from google.colab import files  # >>> EDIT: removed (not on a local runtime; upload replaced below)

# 1. Upload ALL 5 files at once
print("Input files:")
uploaded = {p: None for p in INPUT_16K}  # >>> EDIT: was files.upload(); now the files from the extraction cell

# 2. Load Google's VGGish Model from TF Hub
print("\nLoading VGGish Model from TF Hub...")
model = hub.load('https://tfhub.dev/google/vggish/1')

# Process each uploaded file
for clip_path in uploaded.keys():
    print(f"\n{'='*60}")
    print(f"PROCESSING: {clip_path}")
    print(f"{'='*60}")
    
    # 3. Prepare the audio (VGGish requires exactly 16kHz, mono, 1D flat array)
    y, sr = librosa.load(clip_path, sr=16000, mono=True)

    # 4. Extract 128-D Features Directly (Model handles chunking)
    print(f"Extracting VGGish features from {len(y)/sr:.2f} seconds of audio...")
    # We pass the raw 1D array; it outputs a 2D tensor of shape (num_frames, 128)
    embeddings = model(y)

    # 5. Plot the VGGish Activation
    # Average the 128 dimensions to get an overall "Novelty / Activation" score per frame
    activation = np.mean(np.abs(embeddings.numpy()), axis=1)

    # Each embedding corresponds to 0.96 seconds of audio
    t_axis = np.arange(len(activation)) * 0.96

    peak_frame = np.argmax(activation)
    peak_time = peak_frame * 0.96

    print(f"\nRESULTS:")
    print(f"VGGish Peak Acoustic Novelty Detected at: {peak_time:.2f} seconds")
    print(f"Peak Activation: {activation[peak_frame]:.3f}")

    # Create filename for the image (matches the wav filename)
    VGG_OUT = os.path.join(OUT_DIR, 'vggish_meanabs'); os.makedirs(VGG_OUT, exist_ok=True)  # >>> EDIT: save PNGs under OUT_DIR
    base_name = os.path.join(VGG_OUT, os.path.basename(clip_path).replace('.wav', ''))  # >>> EDIT: was clip_path.replace('.wav', '')
    output_filename = f"{base_name}_VGGISH.png"

    # Plotting
    plt.figure(figsize=(10, 4))
    plt.plot(t_axis, activation, color='purple', linewidth=2, marker='o')
    plt.axvline(peak_time, color='red', linestyle='--', label=f'Peak Event @ {peak_time:.2f}s')
    plt.title(f"VGGish Acoustic Activation (128-D Embedding Magnitude)\n{clip_path}")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Activation Strength")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Save the figure with the matching filename
    plt.savefig(output_filename, dpi=150, bbox_inches='tight')
    print(f"Image saved: {output_filename}")
    
    plt.show()
    
    print(f"{'='*60}\n")

print("ALL FILES PROCESSED. Download the PNG images from the file browser.")

