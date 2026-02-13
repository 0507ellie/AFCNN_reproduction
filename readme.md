# AFCNN - Attention-enhanced CNN for Children's Facial Emotion Recognition

Reproduction of: Wang, F. & Dong, J. (2025). *The application of improved AFCNN model for children's psychological emotion recognition.* Scientific Reports, 15, 24138.

Official code: https://github.com/C3R8U/afcnn-emotion-recognition

---

## Architecture

```
Input (80 x 80 x 3 RGB)
  |
  +-- Conv2D(32, 3x3, same) -> BatchNorm -> ReLU -> MaxPool(2x2) -> ChannelAttention
  +-- Conv2D(64, 3x3, same) -> BatchNorm -> ReLU -> MaxPool(2x2) -> ChannelAttention
  +-- Conv2D(128, 3x3, same) -> BatchNorm -> ReLU -> MaxPool(2x2) -> ChannelAttention
  |
  +-- Flatten -> Dense(256, relu) -> Dropout(0.5) -> Dense(7, softmax)
```

**ChannelAttention module**: GlobalAveragePooling2D -> Dense(1, relu) -> Dense(1, sigmoid) -> scalar broadcast multiply. This is scalar attention (single weight), not per-channel SE-Net style.

---

## Training Configuration

| Parameter | Value |
|---|---|
| Input shape | 80 x 80 x 3 |
| Optimizer | Adam (lr=0.001) |
| LR schedule | Cosine annealing |
| Loss | Categorical crossentropy |
| Batch size | 32 |
| Max epochs | 150 |
| Early stopping | patience=30, monitor=val_loss, restore_best_weights=True |
| Dropout | 0.5 |
| CLAHE | clipLimit=3.0, tileGridSize=(8,8), applied on L channel in LAB space |
| Data split | 70% train / 20% val / 10% test (stratified, seed=42) |
| Augmentation | None during training (matches paper) |
| Class weights | Computed via sklearn balanced class_weight |

---

## Results

### Model: 1200 samples/class (`outputs_official/`)

Trained on `dataset_complete/` (61,610 raw frames, balanced to 1200/class = 8,400 total). Stopped at epoch 37 (best val_accuracy=93.39%).

| Metric | Value |
|---|---|
| **Test accuracy** | **92.86%** |
| Precision (weighted) | 93.02% |
| Recall (weighted) | 92.86% |
| F1-score (weighted) | 92.86% |
| Paper reported accuracy | 86.5% |
| Improvement over paper | +6.36% |

**Per-class breakdown** (test set: 120 samples/class, 840 total):

| Emotion | Precision | Recall | F1-score |
|---|---|---|---|
| Anger | 94.31% | 96.67% | 95.47% |
| Disgust | 91.06% | 93.33% | 92.18% |
| Fear | 90.15% | 99.17% | 94.44% |
| Happy | 99.07% | 88.33% | 93.39% |
| No emotion | 94.96% | 94.17% | 94.56% |
| Sad | 98.28% | 95.00% | 96.61% |
| Surprise | 83.33% | 83.33% | 83.33% |

---

## Preprocessing Pipeline

1. Load image (BGR via OpenCV, Unicode path handling with `np.fromfile` + `cv2.imdecode`)
2. Convert BGR -> RGB
3. Resize to 80x80
4. Balance classes (undersample majority, oversample minority with flip/rotation/brightness augmentation)
5. Apply CLAHE on L channel (RGB -> LAB -> CLAHE on L -> LAB -> RGB)
6. Normalize to [0, 1] (done inside `apply_clahe`, do not normalize twice)
7. Stratified train/val/test split
8. One-hot encode labels

---

## Dataset

**Source**: 1,569 MP4 videos of facial expressions in from CMED and EmoReact. Frames extracted every 5th frame.

**Extracted frames** (`dataset_complete/`): 61,610 images total.

| Emotion | Raw frames | Videos |
|---|---|---|
| Anger | 2,399 | 114 |
| Disgust | 1,939 | 105 |
| Fear | 677 | 19 |
| Happy | 12,274 | 236 |
| No emotion | 47,153 | 743 |
| Sad | 936 | 42 |
| Surprise | 4,520 | 310 |

---

## Files

### Core

| File | Description |
|---|---|
| `model_official.py` | `ChannelAttention` layer, `build_afcnn_model_official()`, `cosine_annealing_schedule()` |
| `data_utils.py` | `EmotionDataset` class (load, balance, CLAHE, split), `apply_clahe()`, `create_tf_dataset()` |
| `train_official.py` | `OfficialTrainingConfig`, `OfficialTrainer` - full training pipeline, saves model + logs + plots |
| `evaluate_official.py` | Loads model + test set, generates confusion matrices, classification report, per-class accuracy chart |

### Inference

| File | Description |
|---|---|
| `test_model.py` | `EmotionPredictor` class - single image, batch. CLI: `--image`, `--folder`|
| `my_test.py` | Minimal single-image test. Edit `image_path` on line 26 and run |
| `test_multiple.py` | Tests one sample per emotion class, prints accuracy summary |

### Data preparation

| File | Description |
|---|---|
| `extract_frames_from_videos.py` | `VideoFrameExtractor` - extracts frames from MP4 videos in `data/` to dataset folder |
| `extract_emoreact_to_complete.py` | Merges EmoReact dataset frames into `dataset_complete/` (4 overlapping emotions) |

### Outputs

| Path | Description |
|---|---|
| `outputs_official/afcnn_official.h5` | Trained model (1200/class), 40.6 MB |
| `outputs_official/training_config.json` | Hyperparameters used |
| `outputs_official/training_log.csv` | Per-epoch loss, accuracy, val_loss, val_accuracy, lr |
| `outputs_official/training_history.png` | Training/validation curves |
| `outputs_official/test_results.json` | Test accuracy, precision, recall, F1 |
| `outputs_official/evaluation_official/` | Confusion matrices (raw + normalized), classification report, per-class accuracy chart |
| `outputs_official_600/` | Same structure as above, for 600/class model |

### Other

| File | Description |
|---|---|
| `requirements.txt` | tensorflow, numpy, opencv-python, matplotlib, seaborn, scikit-learn, Pillow, tqdm, pandas |

---

## Usage

```bash
# Train from scratch
python train_official.py

# Evaluate trained model
python evaluate_official.py

# Test single image
python test_model.py --image path/to/image.jpg

# Test folder of images
python test_model.py --folder path/to/folder

# Quick test (edit image_path in file first)
python my_test.py

# Extract frames from videos
python extract_frames_from_videos.py --video_dir data --output_dir dataset_new --sample_rate 5
```
