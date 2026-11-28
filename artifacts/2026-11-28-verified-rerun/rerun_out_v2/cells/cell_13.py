import torchaudio
import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd
import torch

# Re-init extractor if needed
try:
    extractor
except NameError:
    from beats_trainer import BEATsFeatureExtractor
    extractor = BEATsFeatureExtractor()
    print("Re-initialized extractor")

# Your working setup
beats_model = extractor.model
beats_model.eval()
device = next(beats_model.parameters()).device
print(f"Using device: {device}")

file_paths = list(INPUT_16K)  # >>> EDIT: was five hard-coded /content/*_2MIN.wav paths

# Your key manual timestamps (for red lines and overlap check)
your_notes_times = [43, 48, 54, 56, 60, 62, 65, 74, 78, 79, 88, 89, 90, 93, 95, 96, 104, 105, 109]

# Storage for new spikes and results
all_spikes = []
overlap_summary = []

for filepath in file_paths:
    filename = os.path.basename(filepath)
    print(f"\n{'═'*70}")
    print(f"Processing: {filename}")
    print(f"{'═'*70}")

    try:
        waveform, sr = torchaudio.load(filepath)
        if sr != 16000:
            waveform = torchaudio.transforms.Resample(sr, 16000)(waveform)
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        
        waveform = waveform.to(device)
        duration = waveform.shape[1] / 16000.0
        
        # Your working extraction
        with torch.no_grad():
            output = beats_model.extract_features(waveform)
            if isinstance(output, tuple):
                embeds = output[0]
            else:
                embeds = output
        
        if embeds.dim() == 3 and embeds.shape[0] == 1:
            embeds = embeds.squeeze(0)
        embeds = embeds.cpu().numpy()
        
        activation = np.mean(np.abs(embeds), axis=1)
        time_axis = np.linspace(0, duration, len(activation))

        # Plot (your original style)
        plt.figure(figsize=(12, 5))
        plt.plot(time_axis, activation, color='darkblue', linewidth=2.5)
        plt.title(f"BEATs Activation - {filename}")
        plt.xlabel("Time (seconds)")
        plt.ylabel("Mean Abs Latent Value")
        plt.grid(True, alpha=0.3)

        # Red dashed lines for your notes
        for t in your_notes_times:
            if t <= duration:
                plt.axvline(t, color='red', linestyle='--', alpha=0.5, linewidth=1.2)

        plt.tight_layout()
        plt.show()
        # Peak
        peak_idx = np.argmax(activation)
        peak_time = time_axis[peak_idx]
        peak_val = activation[peak_idx]
        print(f"Strongest spike at ~{peak_time:.1f}s (value {peak_val:.3f})")

        # New: Auto-detect spikes above mean + 1.8 std
        mean_a = np.mean(activation)
        std_a = np.std(activation)
        thresh = mean_a + 1.8 * std_a
        spike_mask = activation > thresh
        spike_times = time_axis[spike_mask]
        spike_values = activation[spike_mask]

        print(f"Detected {len(spike_times)} spikes above threshold {thresh:.4f}")
        for t, v in zip(spike_times, spike_values):
            print(f"  - {t:.1f}s (act {v:.3f})")
            all_spikes.append({
                'file': filename,
                'time_sec': round(t, 1),
                'activation': round(v, 4),
                'above_threshold': round(v - thresh, 4)
            })

        # Overlap with your notes
        matched = [t for t in spike_times if any(abs(t - nt) < 2.0 for nt in your_notes_times)]
        overlap_summary.append({
            'file': filename,
            'detected_spikes': len(spike_times),
            'matched_your_notes': len(matched),
            'matched_times': matched
        })

    except Exception as e:
        print(f"ERROR on {filename}: {str(e)}")
        continue

# Final summary
df_spikes = pd.DataFrame(all_spikes)
BEATS_A_CSV = os.path.join(OUT_DIR, 'beats_auto_spikes.csv')  # >>> EDIT: path
df_spikes.to_csv(BEATS_A_CSV, index=False)  # >>> EDIT: was '/content/beats_auto_spikes.csv'
print("\nSaved new spikes:", BEATS_A_CSV)  # >>> EDIT: path
print(df_spikes)

print("\nOverlap Summary:")
for item in overlap_summary:
    print(f"{item['file']}: {item['matched_your_notes']}/{item['detected_spikes']} spikes matched your notes")
    if item['matched_times']:
        print(f"  Matched: {item['matched_times']}")

print("\nNext: Play any new times from the CSV that aren't in your notes!")

