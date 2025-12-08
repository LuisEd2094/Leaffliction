import argparse
import json
import logging
import math
import subprocess
import sys
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models, transforms

from Augmentation import process_root_folder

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


def validate_and_max_files(root_path: str) -> Tuple[bool, Optional[int]]:
    """
    Validate that `root_path` exists and has the structure:
        root/
          subfolder1/
            files...
          subfolder2/
            files...
    (i.e., root contains subfolders and those subfolders contain files only — no nested subfolders).
    Then compute the maximum number of non-hidden files among all subfolders.

    Args:
        root_path: filesystem path to the root folder to check.

    Returns:
        A tuple (is_valid_structure, max_files) where:
          - is_valid_structure: True if the structure matches the requirement, False otherwise.
          - max_files: the maximum non-hidden file count among the subfolders if valid; otherwise None.

    Notes:
        - Hidden files (names starting with '.') are ignored.
        - Symlinks that point to files count as files; symlinks that point to directories count as directories.
    """
    p = Path(root_path)

    if not p.exists() or not p.is_dir():
        return False, None

    # immediate child directories only
    child_dirs = [d for d in p.iterdir() if d.is_dir()]

    # If there are no subfolders, that doesn't match "Folder: --SubFolder" structure.
    if not child_dirs:
        return False, None

    structure_ok = True
    file_counts = []

    for d in child_dirs:
        # Check for nested directories inside this subfolder
        has_nested_dir = False
        file_count = 0
        for item in d.iterdir():
            if item.is_dir():
                has_nested_dir = True
                break
            elif item.is_file():
                # ignore hidden files
                if not item.name.startswith('.'):
                    file_count += 1

        if has_nested_dir:
            structure_ok = False
            break
        else:
            file_counts.append(file_count)

    if not structure_ok:
        return False, None
    if max(file_counts) == 0:
        return False, None

    return True, max(file_counts)


def get_target_files(n: int) -> int:
    """
    Approximate `n` to a nearby "magnitude" number and return the rounded integer.

    Rules used:
    - Use 2 significant digits when the first two digits are less than 15 (and the
      number has at least 3 digits), otherwise use 1 significant digit.
      Examples: 11521 -> 12000, 1500 -> 2000, 999 -> 1000.

    Args:
        n: integer to approximate. If n <= 0 it will be returned unchanged.

    Returns:
        rounded_int: integer rounded to a "nice" value within the same magnitude.
    """
    if n <= 0:
        return int(n)

    s = str(int(n))
    first_two = int(s[:2]) if len(s) >= 2 else int(s)

    sig = 2 if first_two < 15 and len(s) > 2 else 1

    digits = int(math.floor(math.log10(n))) + 1
    shift = digits - sig
    if shift >= 0:
        rounded = int(round(n / (10**shift)) * (10**shift))
    else:
        rounded = int(round(n * (10 ** (-shift))) / (10 ** (-shift)))

    # If the original number is exactly the rounded value, bump it according to rules:
    # - For numbers < 1000: double (e.g., 100 -> 200)
    # - For numbers >= 1000: increment the grouped leading value based on thousands groups
    #   (e.g., 2000 -> 3000, 10000 -> 11000)
    if int(n) == rounded:
        if rounded < 1000:
            return rounded * 2
        # determine thousands-group base (1, 1k, 1M, ...)
        group = (len(str(rounded)) - 1) // 3
        base = 1000**group
        leading = rounded // base
        leading += 1
        return int(leading * base)

    return int(rounded)


def run_transformations_subprocess(augmented_root: Path, logger) -> Path:
    """
    Run Transformation.py via subprocess for each class subfolder in `augmented_root`.

    Creates `transformed_directory/<augmented_root.name>/<class>` and writes outputs there.
    """

    dest_root = augmented_root.parent / "transformed_directory" / augmented_root.name
    dest_root.mkdir(parents=True, exist_ok=True)

    for class_dir in sorted(p for p in augmented_root.iterdir() if p.is_dir()):
        dest_dir = dest_root / class_dir.name
        dest_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "Transformation.py",
            "-src",
            str(class_dir),
            "-dst",
            str(dest_dir),
            "-q",
        ]
        logger.info("Running transform: %s", " ".join(cmd))
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError:
            logger.exception("Transformation failed for %s", class_dir)

    logger.info("Transformed dataset created at: %s", dest_root)
    return dest_root


def _get_device(logger) -> torch.device:
    """Select training device (CUDA if available)."""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Training on device: %s", device)
    return device


def _build_transforms(image_size: int, mean: list, std: list) -> transforms.Compose:
    """Create image transforms for training/validation."""

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def _load_dataset(
    data_root: Path, transform: transforms.Compose, logger
) -> Optional[datasets.ImageFolder]:
    """Load dataset and ensure it contains images."""

    dataset = datasets.ImageFolder(str(data_root), transform=transform)
    if len(dataset) == 0:
        logger.error("No images found under %s", data_root)
        return None
    return dataset


def _split_dataset(dataset, val_split: float, logger):
    """Split dataset into train/val subsets."""

    n_val = int(len(dataset) * val_split)
    n_train = max(len(dataset) - n_val, 1)
    if n_val == 0:
        logger.warning("Validation split too small; adjusting to at least 1 sample")
        n_val = 1
        n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(dataset, [n_train, n_val])
    return train_ds, val_ds


def _make_dataloaders(train_ds, val_ds, batch_size: int, num_workers: int):
    """Create DataLoaders for train and validation sets."""

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader


def _build_model(num_classes: int, device: torch.device) -> nn.Module:
    """Initialize a ResNet18 model for the given number of classes."""

    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.to(device)
    return model


def _train_epochs(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion,
    optimizer,
    device: torch.device,
    epochs: int,
    logger,
):
    """Run the training/validation loop for the specified epochs."""

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        train_loss = running_loss / len(train_loader.dataset)

        model.eval()
        correct, total, val_loss_sum = 0, 0, 0.0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss_sum += loss.item() * images.size(0)
                preds = outputs.argmax(1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_loss = val_loss_sum / len(val_loader.dataset)
        val_acc = correct / total if total else 0.0
        logger.info(
            "Epoch %d/%d - train_loss: %.4f val_loss: %.4f val_acc: %.4f",
            epoch + 1,
            epochs,
            train_loss,
            val_loss,
            val_acc,
        )


def train_model(
    data_root: Path,
    logger,
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 1e-3,
    val_split: float = 0.2,
    num_workers: int = 2,
    image_size: int = 224,
    mean: Optional[list] = None,
    std: Optional[list] = None,
    model_path: str = "leaf_model_resnet18.pt",
    classes_path: str = "leaf_model_resnet18.classes.json",
):
    """Train a simple classifier (ResNet18) on a folder-structured dataset.

    Expects class subfolders under `data_root`.
    """

    mean = mean or DEFAULT_CONFIG["normalize_mean"]
    std = std or DEFAULT_CONFIG["normalize_std"]

    device = _get_device(logger)
    transform = _build_transforms(image_size, mean, std)
    dataset = _load_dataset(data_root, transform, logger)
    if dataset is None:
        return

    train_ds, val_ds = _split_dataset(dataset, val_split, logger)
    train_loader, val_loader = _make_dataloaders(
        train_ds, val_ds, batch_size, num_workers
    )

    model = _build_model(num_classes=len(dataset.classes), device=device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    _train_epochs(
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        device,
        epochs,
        logger,
    )

    # Save to current working directory (where script is run from)
    out_dir = Path.cwd()
    model_out = (
        (out_dir / model_path)
        if not Path(model_path).is_absolute()
        else Path(model_path)
    )
    classes_out = (
        out_dir / classes_path
        if not Path(classes_path).is_absolute()
        else Path(classes_path)
    )

    model_out.parent.mkdir(parents=True, exist_ok=True)
    classes_out.parent.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), model_out)
    classes = list(dataset.classes)
    classes_out.write_text(json.dumps(classes))
    logger.info("Saved model to %s", model_out)
    logger.info("Saved classes to %s", classes_out)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Increase, Modify, Transform, and Train model from images."
    )
    parser.add_argument(
        "-d",
        "--dir",
        dest="dir",
        required=False,
        help=(
            "Root folder containing subfolders. Each subfolder will be treated as a "
            "separate class. Not required if using --train-only-dir."
        ),
    )
    parser.add_argument(
        "--train-only-dir",
        dest="train_only_dir",
        help=(
            "If set, skip augmentation/transformation and train directly on this "
            "folder (class subfolders expected)."
        ),
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--image-size", type=int, default=None, help="Override image size from config"
    )
    parser.add_argument(
        "--config", default="config.yaml", help="Path to shared config YAML"
    )
    return parser.parse_args()


def configure_logger():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s"
    )
    return logging.getLogger(__name__)


def train_only_flow(args, logger, config):
    train_root = Path(args.train_only_dir)
    if not train_root.exists() or not train_root.is_dir():
        logger.error("Provided --train-only-dir is not a directory: %s", train_root)
        exit(1)
    logger.info("Training directly on provided directory: %s", train_root)

    image_size = args.image_size or config["image_size"]
    train_model(
        train_root,
        logger,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        val_split=args.val_split,
        num_workers=args.num_workers,
        image_size=image_size,
        mean=config["normalize_mean"],
        std=config["normalize_std"],
        model_path=config["model_path"],
        classes_path=config["classes_path"],
    )


def full_pipeline_flow(args, logger, config):
    valid, max_files = validate_and_max_files(args.dir)
    if not valid:
        logger.error("Invalid folder structure.")
        exit(1)
    logger.info(
        f"Structure valid: {valid}, Max non-hidden files in a subfolder: {max_files}"
    )
    target_per_folder = get_target_files(max_files)
    logger.info(f"Approximate to magnitude: {target_per_folder}")
    augmented_dir = process_root_folder(
        root=args.dir, target_per_folder=target_per_folder, logger=logger
    )
    transformed_dir = run_transformations_subprocess(Path(augmented_dir), logger)
    image_size = args.image_size or config["image_size"]
    train_model(
        transformed_dir,
        logger,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        val_split=args.val_split,
        num_workers=args.num_workers,
        image_size=image_size,
        mean=config["normalize_mean"],
        std=config["normalize_std"],
        model_path=config["model_path"],
        classes_path=config["classes_path"],
    )


def main():
    args = parse_args()
    logger = configure_logger()
    config = load_config(Path(args.config))

    if args.train_only_dir:
        train_only_flow(args, logger, config)
    elif args.dir:
        full_pipeline_flow(args, logger, config)
    else:
        logger.error("Either -d/--dir or --train-only-dir must be provided.")
        exit(1)


if __name__ == "__main__":
    main()
