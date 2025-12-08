import argparse
import json
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import torch
import yaml
from PIL import Image
from torchvision import models, transforms

DEFAULT_CONFIG = {
    "image_size": 224,
    "model_path": "leaf_model_resnet18.pt",
    "classes_path": "leaf_model_resnet18.classes.json",
    "normalize_mean": [0.485, 0.456, 0.406],
    "normalize_std": [0.229, 0.224, 0.225],
}


def load_config(config_path: Path) -> dict:
    """Load YAML config and merge with defaults."""

    if config_path.exists():
        data = yaml.safe_load(config_path.read_text()) or {}
        if not isinstance(data, dict):
            raise ValueError("Config file must contain a mapping of keys to values.")
    else:
        data = {}

    merged = {**DEFAULT_CONFIG, **data}
    return merged


def load_classes(path: Path) -> List[str]:
    """Load class names from a JSON file.

    Args:
        path: Path to a JSON file containing a list of class names.

    Returns:
        List of class names in index order.
    """
    data = json.loads(path.read_text())
    if not isinstance(data, list):
        raise ValueError("Classes file must contain a JSON list.")
    return data


def build_transforms(image_size: int, mean: list, std: list) -> transforms.Compose:
    """Transforms matching training pipeline."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def load_model(
    model_path: Path, num_classes: int, device: torch.device
) -> torch.nn.Module:
    """Load ResNet18 with saved weights and adjusted head."""
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def predict_image(
    image_path: Path,
    model: torch.nn.Module,
    tfm: transforms.Compose,
    device: torch.device,
    mean: list,
    std: list,
) -> Tuple[str, float, Image.Image, Image.Image]:
    """Run prediction on a single image.

    Returns:
        (predicted_label, confidence, original_image, transformed_image_for_display)
    """
    img = Image.open(image_path).convert("RGB")
    tensor = tfm(img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        conf, idx = torch.max(probs, dim=0)
    # Build display version of transformed tensor (denormalize)
    mean_t = torch.tensor(mean).view(3, 1, 1)
    std_t = torch.tensor(std).view(3, 1, 1)
    disp = tensor[0].cpu() * std_t + mean_t
    disp = disp.clamp(0, 1)
    disp_img = transforms.ToPILImage()(disp)
    return idx.item(), float(conf.item()), img, disp_img


def show_images(original: Image.Image, transformed: Image.Image, title: str):
    """Display original and transformed images side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(original)
    axes[0].set_title("Original")
    axes[0].axis("off")

    axes[1].imshow(transformed)
    axes[1].set_title("Transformed (model input)")
    axes[1].axis("off")

    fig.suptitle(title)
    plt.tight_layout()
    plt.show()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Predict leaf disease and show image + model input."
    )
    parser.add_argument("image", help="Path to input image")
    parser.add_argument(
        "--model", help="Path to trained model weights (overrides config)"
    )
    parser.add_argument(
        "--classes",
        help="Path to JSON file with class list (overrides config)",
    )
    parser.add_argument(
        "--config", default="config.yaml", help="Path to shared config YAML"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(Path(args.config))

    image_path = Path(args.image)
    model_path = Path(args.model) if args.model else Path(config["model_path"])
    classes_path = Path(args.classes) if args.classes else Path(config["classes_path"])

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not classes_path.exists():
        raise FileNotFoundError(f"Classes file not found: {classes_path}")

    classes = load_classes(classes_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_size = config["image_size"]
    mean = config["normalize_mean"]
    std = config["normalize_std"]
    tfm = build_transforms(image_size, mean, std)
    model = load_model(model_path, num_classes=len(classes), device=device)

    idx, conf, original, transformed = predict_image(
        image_path, model, tfm, device, mean, std
    )
    label = classes[idx]
    print(f"Prediction: {label} (confidence: {conf:.4f})")

    show_images(original, transformed, title=f"Pred: {label} ({conf:.2%})")


if __name__ == "__main__":
    main()
