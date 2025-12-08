# Leaffliction

A complete pipeline for leaf disease classification using deep learning. This project augments, transforms, trains, and predicts plant diseases from leaf images.

## Project Structure

```
Leaffliction/
├── Augmentation.py          # Image augmentation (rotation, blur, contrast, etc.)
├── Transformation.py        # PlantCV-based image processing
├── train.py                # Training pipeline (augment → transform → train)
├── predict.py              # Inference and visualization
├── Distribution.py         # Dataset distribution analysis
├── config.yaml            # Shared configuration (image size, paths, normalization)
├── requirements.txt       # Python dependencies
├── Apple/                 # Original dataset (class subfolders)
├── Grape/                 # Original dataset (class subfolders)
└── augmented_directory/   # Generated augmented and transformed data
```

## Features

- **Data Augmentation**: 6 augmentation types (rotation, blur, contrast, scaling, illumination, projective)
- **Image Transformation**: PlantCV-based leaf segmentation and analysis
- **Training Pipeline**: End-to-end from raw images to trained ResNet18 model
- **Inference**: Load trained model, predict disease, and visualize results
- **Config-Driven**: Centralized YAML config for reproducibility

## Setup

### Prerequisites

- Python 3.10+
- (Optional) NVIDIA GPU with CUDA drivers for faster training

### Installation

1. Clone the repository:
```bash
git clone https://github.com/LuisEd2094/Leaffliction.git
cd Leaffliction
```

2. Create a virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. (Optional) Install pre-commit hooks:
```bash
pre-commit install
```

## Machine Learning Model

### ResNet18 (Residual Network)

The project uses **ResNet18**, a deep convolutional neural network with 18 layers, pretrained on ImageNet.

**Why ResNet18?**
- **Transfer Learning**: Pretrained weights capture general visual features (edges, textures, shapes) learned from 1.2M images
- **Residual Connections**: Skip connections prevent vanishing gradient problem, allowing deeper networks to train effectively
- **Lightweight**: 18 layers is computationally efficient while maintaining high accuracy
- **Proven Performance**: State-of-the-art for image classification tasks, especially with limited training data

**Architecture Overview**:
1. **Backbone (feature extraction)**: ResNet18 convolutional layers extract hierarchical leaf features
2. **Adaptive pooling**: Global average pooling reduces spatial dimensions
3. **Classifier (task-specific head)**: Fully connected layer with output neurons = number of disease classes
4. **Output**: Softmax probabilities for each disease category

**Fine-tuning Strategy**:
- Load ImageNet-pretrained weights (retains general visual knowledge)
- Replace final fully connected layer to match number of leaf disease classes (4 for Apple, 4 for Grape)
- Train end-to-end on augmented/transformed leaf images

**Training Parameters**:
- **Optimizer**: Adam (adaptive learning rate)
- **Loss Function**: CrossEntropyLoss (multi-class classification)
- **Learning Rate**: 0.001 (adjustable via `--lr`)
- **Batch Size**: 32 (adjustable via `--batch-size`)

## Usage

### Configuration

Edit `config.yaml` to customize:
- `image_size`: Input image size for model (default: 224)
- `model_path`: Where to save/load trained model
- `classes_path`: Where to save/load class names
- `normalize_mean` / `normalize_std`: ImageNet normalization values

### Training

**Full pipeline** (augmentation → transformation → training):
```bash
python train.py -d Apple/
```

**Train on pre-processed data** (skip augmentation/transformation):
```bash
python train.py --train-only-dir augmented_directory/transformed_directory/Apple/
```

**Training options**:
- `--epochs`: Number of training epochs (default: 5)
- `--batch-size`: Batch size (default: 32)
- `--lr`: Learning rate (default: 0.001)
- `--val-split`: Validation split ratio (default: 0.2)
- `--num-workers`: DataLoader workers (default: 2)
- `--image-size`: Override config image size
- `--config`: Path to config YAML (default: config.yaml)

**Output**:
- `leaf_model_resnet18.pt`: Trained model weights
- `leaf_model_resnet18.classes.json`: Class names in order

### Prediction

```bash
python predict.py path/to/image.jpg
```

**Prediction options**:
- `--model`: Override model path from config
- `--classes`: Override classes file from config
- `--config`: Path to config YAML (default: config.yaml)

**Output**: Displays side-by-side original and model-input images with prediction label and confidence.

### Augmentation (standalone)

**Augment a single image** (creates 6 variants):
```bash
python Augmentation.py --path path/to/image.jpg
```

**Balance a dataset** (fill each subfolder to target count):
```bash
python Augmentation.py --root Apple/ --num 3000
```

### Transformation (standalone)

```bash
python Transformation.py -src augmented_directory/Apple/Apple_healthy/ -dst transformed_output/
```

**Options**:
- `-q, --quiet`: Suppress verbose output (only shows errors)

## Data Pipeline

1. **Original Dataset**: `Apple/Apple_Black_rot/`, `Apple/Apple_healthy/`, etc.
2. **Augmentation**: `augmented_directory/Apple/Apple_Black_rot/` (6× more images)
3. **Transformation**: `augmented_directory/transformed_directory/Apple/Apple_Black_rot/` (PlantCV processed)
4. **Training**: ResNet18 trained on transformed images
5. **Inference**: Predict on new leaf images

## Expected Results

- **Epoch 1**: ~92% validation accuracy
- **Epoch 5**: ~96-97% validation accuracy
- Training on CPU: ~5-10 min per epoch (depending on dataset size)
- Training on GPU: ~1-2 min per epoch

## Development

### Pre-commit Hooks

Enabled hooks (see `.pre-commit-config.yaml`):
- `trailing-whitespace`, `end-of-file-fixer`, `check-yaml`
- `black` (Python formatter)
- `isort` (import sorting)

Run manually:
```bash
pre-commit run --all-files
```

### Testing

```bash
pytest tests/
```

## Troubleshooting

**CUDA not detected**:
- Install NVIDIA drivers: `sudo ubuntu-drivers autoinstall`
- Reboot and verify: `nvidia-smi`

**Model not loading**:
- Ensure `leaf_model_resnet18.pt` and `leaf_model_resnet18.classes.json` exist
- Check paths in `config.yaml`

**Low accuracy**:
- Increase epochs: `--epochs 10`
- Ensure augmentation produced varied images
- Check class balance in dataset
