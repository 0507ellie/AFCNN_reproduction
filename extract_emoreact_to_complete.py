"""
Extract frames from EmoReact Train videos and save to dataset_complete folder.
Only extracts the 4 overlapping emotions: happy, surprise, disgust, fear.

The user's existing workflow will later sample 600 per class from dataset_complete.
"""

import os
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import shutil

# Emotion mapping: EmoReact column index → AFCNN folder name
EMOTION_MAPPING = {
    3: 'happy',      # Happiness (column 4, index 3)
    4: 'surprise',   # Surprise (column 5, index 4)
    5: 'disgust',    # Disgust (column 6, index 5)
    6: 'fear'        # Fear (column 7, index 6)
}

# Paths
EMOREACT_DIR = r"C:\Users\chang\OneDrive\文件\AFCNN\EmoReact"
VIDEO_DIR = os.path.join(EMOREACT_DIR, "Data", "Train")
LABELS_FILE = os.path.join(EMOREACT_DIR, "Labels", "train_labels.text")

# AFCNN paths
AFCNN_DIR = r"C:\Users\chang\OneDrive\文件\AFCNN"
CURRENT_DATASET = os.path.join(AFCNN_DIR, "dataset")
OUTPUT_DIR = os.path.join(AFCNN_DIR, "dataset_complete")

# Settings
TARGET_SIZE = (80, 80)  # Match AFCNN
SAMPLE_RATE = 5  # Every 5th frame


def load_labels(labels_file):
    """Load emotion labels"""
    labels = []
    with open(labels_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                parts = line.split(',')
                if len(parts) >= 9:
                    emotion_labels = [int(x) for x in parts[:8]]
                    labels.append(emotion_labels)
    return labels


def get_video_files(video_dir):
    """Get sorted MP4 files"""
    files = [f for f in os.listdir(video_dir) if f.lower().endswith('.mp4')]
    files.sort()
    return files


def get_dominant_emotion(emotion_labels):
    """Get dominant emotion from the 4 overlapping emotions"""
    relevant_emotions = [(idx, emotion_labels[idx]) for idx in EMOTION_MAPPING.keys()]
    active = [idx for idx, val in relevant_emotions if val == 1]

    if len(active) == 0:
        return None
    elif len(active) == 1:
        return active[0]
    else:
        # Multi-label: return first active
        return active[0]


def extract_and_save_frames(video_path, emotion_name, video_name):
    """Extract frames and save directly to dataset_complete"""
    # Create emotion directory
    emotion_dir = os.path.join(OUTPUT_DIR, emotion_name)
    os.makedirs(emotion_dir, exist_ok=True)

    # Get starting index
    existing = [f for f in os.listdir(emotion_dir) if f.endswith('.jpg')]
    start_idx = len(existing)

    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 0

    frame_count = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Sample every Nth frame
        if frame_count % SAMPLE_RATE == 0:
            # Resize
            frame_resized = cv2.resize(frame, TARGET_SIZE)

            # Save frame
            output_path = os.path.join(
                emotion_dir,
                f"{emotion_name}_{start_idx + saved_count:05d}.jpg"
            )

            # Handle Unicode paths
            success, encoded = cv2.imencode('.jpg', frame_resized)
            if success:
                with open(output_path, 'wb') as f:
                    f.write(encoded.tobytes())
                saved_count += 1

        frame_count += 1

    cap.release()
    return saved_count


def copy_existing_dataset():
    """Copy existing AFCNN dataset to dataset_complete"""
    print("\nCopying existing AFCNN dataset to dataset_complete...")

    for emotion in ['anger', 'disgust', 'fear', 'happy', 'no emotion', 'sad', 'surprise']:
        src_dir = os.path.join(CURRENT_DATASET, emotion)
        dst_dir = os.path.join(OUTPUT_DIR, emotion)

        if os.path.exists(src_dir):
            if os.path.exists(dst_dir):
                print(f"  {emotion}: already exists in dataset_complete, skipping...")
            else:
                print(f"  {emotion}: copying...")
                shutil.copytree(src_dir, dst_dir)
                file_count = len([f for f in os.listdir(dst_dir) if f.endswith('.jpg') or f.endswith('.png')])
                print(f"    Copied {file_count} images")


def main():
    print("=" * 80)
    print("EMOREACT → DATASET_COMPLETE EXTRACTION")
    print("=" * 80)
    print(f"EmoReact videos: {VIDEO_DIR}")
    print(f"Current AFCNN dataset: {CURRENT_DATASET}")
    print(f"Output (dataset_complete): {OUTPUT_DIR}")
    print(f"Sample rate: every {SAMPLE_RATE} frames")
    print("=" * 80)

    # Step 1: Copy existing dataset
    copy_existing_dataset()

    # Step 2: Load EmoReact labels
    print("\nLoading EmoReact labels...")
    labels = load_labels(LABELS_FILE)
    print(f"  Loaded {len(labels)} labels")

    # Step 3: Get video files
    print("\nGetting video files...")
    video_files = get_video_files(VIDEO_DIR)
    print(f"  Found {len(video_files)} videos")

    # Verify counts
    count = min(len(labels), len(video_files))

    # Step 4: Extract frames from EmoReact
    print("\n" + "=" * 80)
    print("EXTRACTING EMOREACT FRAMES")
    print("=" * 80)

    stats = {e: {'videos': 0, 'frames': 0} for e in EMOTION_MAPPING.values()}
    skipped = 0

    for i in tqdm(range(count), desc="Processing EmoReact videos"):
        video_file = video_files[i]
        emotion_labels = labels[i]

        # Get dominant emotion
        emotion_idx = get_dominant_emotion(emotion_labels)

        if emotion_idx is None:
            skipped += 1
            continue

        emotion_name = EMOTION_MAPPING[emotion_idx]

        # Extract and save
        video_path = os.path.join(VIDEO_DIR, video_file)
        saved = extract_and_save_frames(video_path, emotion_name, video_file)

        if saved > 0:
            stats[emotion_name]['videos'] += 1
            stats[emotion_name]['frames'] += saved

    # Step 5: Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    print("\nEmoReact frames added:")
    for emotion in ['happy', 'surprise', 'disgust', 'fear']:
        videos = stats[emotion]['videos']
        frames = stats[emotion]['frames']
        avg = frames / videos if videos > 0 else 0
        print(f"  {emotion:12s}: +{frames:5d} frames from {videos:3d} videos (avg {avg:.1f})")

    print(f"\n  Skipped: {skipped} videos (no relevant emotion)")

    print("\n" + "-" * 80)
    print("FINAL DATASET_COMPLETE COUNTS:")
    print("-" * 80)

    for emotion in ['anger', 'disgust', 'fear', 'happy', 'no emotion', 'sad', 'surprise']:
        emotion_dir = os.path.join(OUTPUT_DIR, emotion)
        if os.path.exists(emotion_dir):
            count = len([f for f in os.listdir(emotion_dir)
                        if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
            print(f"  {emotion:15s}: {count:5d} images")

    print("=" * 80)
    print("\nDone! Dataset saved to: dataset_complete/")
    print("\nNext step: Use your existing workflow to sample 600 per class")


if __name__ == "__main__":
    main()
