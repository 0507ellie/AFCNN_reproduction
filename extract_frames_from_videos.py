"""
Extract Frames from Video Files
Processes MP4 videos in data/ folder and extracts frames to dataset/ folder
"""

import os
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import argparse


class VideoFrameExtractor:
    """Extract frames from emotion videos"""

    def __init__(self, video_dir, output_dir, target_size=(80, 80)):
        """
        Initialize extractor

        Args:
            video_dir: Directory containing video files (data/)
            output_dir: Directory to save extracted frames (dataset/)
            target_size: Size to resize frames to (80, 80)
        """
        self.video_dir = video_dir
        self.output_dir = output_dir
        self.target_size = target_size

        # Emotion categories
        self.emotions = ['anger', 'disgust', 'fear', 'happy', 'no emotion', 'sad', 'surprise']

        # Statistics
        self.stats = {emotion: {'videos': 0, 'frames': 0} for emotion in self.emotions}

    def extract_frames_from_video(self, video_path, emotion, sample_rate=1):
        """
        Extract frames from a single video

        Args:
            video_path: Path to video file
            emotion: Emotion label
            sample_rate: Extract every Nth frame (1 = all frames, 5 = every 5th frame)

        Returns:
            List of extracted frames
        """
        frames = []

        # Open video
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            print(f"  [ERROR] Cannot open video: {video_path}")
            return frames

        frame_count = 0
        extracted_count = 0

        while True:
            ret, frame = cap.read()

            if not ret:
                break

            # Sample frames based on sample_rate
            if frame_count % sample_rate == 0:
                # Resize to target size
                frame_resized = cv2.resize(frame, self.target_size)
                frames.append(frame_resized)
                extracted_count += 1

            frame_count += 1

        cap.release()
        return frames

    def save_frames(self, frames, emotion, video_name):
        """
        Save extracted frames as images

        Args:
            frames: List of frame arrays
            emotion: Emotion label
            video_name: Original video filename (for naming)
        """
        # Create output directory for this emotion
        emotion_output_dir = os.path.join(self.output_dir, emotion)
        os.makedirs(emotion_output_dir, exist_ok=True)

        # Get base name without extension
        base_name = Path(video_name).stem

        # Check existing files to continue numbering
        existing_files = [f for f in os.listdir(emotion_output_dir)
                         if f.startswith(f"{emotion}_")]

        if existing_files:
            # Find highest number
            numbers = []
            for f in existing_files:
                try:
                    num = int(f.split('_')[1].split('.')[0])
                    numbers.append(num)
                except:
                    pass
            start_idx = max(numbers) + 1 if numbers else 0
        else:
            start_idx = 0

        # Save each frame
        saved_count = 0
        for i, frame in enumerate(frames):
            frame_idx = start_idx + i
            output_path = os.path.join(
                emotion_output_dir,
                f"{emotion}_{frame_idx:05d}.jpg"
            )

            # Save frame (handle Unicode paths using imencode + write)
            # cv2.imwrite() fails with Chinese characters in path
            try:
                # Encode image to JPEG format in memory
                success, encoded_image = cv2.imencode('.jpg', frame)

                if success:
                    # Write bytes directly to file
                    with open(output_path, 'wb') as f:
                        f.write(encoded_image.tobytes())
                    saved_count += 1
                else:
                    print(f"    [WARNING] Failed to encode frame {i}")
            except Exception as e:
                print(f"    [ERROR] Failed to save {output_path}: {e}")

        return saved_count

    def process_all_videos(self, sample_rate=1, max_frames_per_video=None):
        """
        Process all videos in the data directory

        Args:
            sample_rate: Extract every Nth frame (1=all, 5=every 5th)
            max_frames_per_video: Maximum frames to extract per video (None=all)
        """
        print("=" * 70)
        print("VIDEO FRAME EXTRACTION")
        print("=" * 70)
        print(f"Video directory: {self.video_dir}")
        print(f"Output directory: {self.output_dir}")
        print(f"Target size: {self.target_size}")
        print(f"Sample rate: every {sample_rate} frame(s)")
        if max_frames_per_video:
            print(f"Max frames per video: {max_frames_per_video}")
        print()

        # Process each emotion
        for emotion in self.emotions:
            emotion_video_dir = os.path.join(self.video_dir, emotion)

            if not os.path.exists(emotion_video_dir):
                print(f"[SKIP] {emotion}: directory not found")
                continue

            # Find all MP4 files (recursively, including Person_X subfolders)
            video_files = []
            for root, dirs, files in os.walk(emotion_video_dir):
                for file in files:
                    if file.endswith('.mp4'):
                        video_files.append(os.path.join(root, file))

            if not video_files:
                print(f"[SKIP] {emotion}: no videos found")
                continue

            print(f"\n{emotion.upper()}: {len(video_files)} videos")
            print("-" * 70)

            self.stats[emotion]['videos'] = len(video_files)
            total_frames = 0

            # Process each video with progress bar
            for video_path in tqdm(video_files, desc=f"Processing {emotion}"):
                # Extract frames
                frames = self.extract_frames_from_video(
                    video_path,
                    emotion,
                    sample_rate=sample_rate
                )

                # Limit frames if specified
                if max_frames_per_video and len(frames) > max_frames_per_video:
                    frames = frames[:max_frames_per_video]

                if frames:
                    # Save frames
                    saved = self.save_frames(frames, emotion, os.path.basename(video_path))
                    total_frames += saved

            self.stats[emotion]['frames'] = total_frames
            print(f"  Extracted {total_frames} frames")

        # Print summary
        self.print_summary()

    def print_summary(self):
        """Print extraction summary"""
        print("\n" + "=" * 70)
        print("EXTRACTION SUMMARY")
        print("=" * 70)

        total_videos = 0
        total_frames = 0

        for emotion in self.emotions:
            videos = self.stats[emotion]['videos']
            frames = self.stats[emotion]['frames']
            total_videos += videos
            total_frames += frames

            if videos > 0:
                avg_frames = frames / videos
                print(f"{emotion:12s}: {videos:4d} videos, {frames:6d} frames ({avg_frames:.1f} avg)")

        print("-" * 70)
        print(f"{'TOTAL':12s}: {total_videos:4d} videos, {total_frames:6d} frames")
        print("=" * 70)


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Extract frames from emotion videos')

    parser.add_argument(
        '--video_dir',
        type=str,
        default=r"C:\Users\chang\OneDrive\文件\AFCNN\data",
        help='Directory containing video files (default: data/)'
    )

    parser.add_argument(
        '--output_dir',
        type=str,
        default=r"C:\Users\chang\OneDrive\文件\AFCNN\dataset_new",
        help='Directory to save extracted frames (default: dataset_new/)'
    )

    parser.add_argument(
        '--size',
        type=int,
        default=80,
        help='Target image size (default: 80 for 80x80)'
    )

    parser.add_argument(
        '--sample_rate',
        type=int,
        default=5,
        help='Extract every Nth frame (default: 5 for every 5th frame)'
    )

    parser.add_argument(
        '--max_frames',
        type=int,
        default=None,
        help='Maximum frames per video (default: None for all frames)'
    )

    args = parser.parse_args()

    # Create extractor
    extractor = VideoFrameExtractor(
        video_dir=args.video_dir,
        output_dir=args.output_dir,
        target_size=(args.size, args.size)
    )

    # Process all videos
    extractor.process_all_videos(
        sample_rate=args.sample_rate,
        max_frames_per_video=args.max_frames
    )

    print("\nDone! Frames saved to:", args.output_dir)
    print("\nNext steps:")
    print("1. Check the extracted frames")
    print("2. Update train_official.py to use new dataset directory")
    print("3. Run: python train_official.py")


if __name__ == "__main__":
    main()
