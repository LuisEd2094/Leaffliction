import math
from pathlib import Path
from typing import Optional, Tuple

from Augmentation import process_root_folder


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


if __name__ == "__main__":
    import argparse
    import logging

    parser = argparse.ArgumentParser(
        description="Increase, Modify and Train model from images."
    )
    parser.add_argument(
        "-d",
        "--dir",
        dest="dir",
        required=True,
        help="Root folder containing subfolders. Each subfolder will be treated as a separate class.",
    )

    args = parser.parse_args()

    # Simple console logger for the CLI entrypoint. Libraries shouldn't
    # configure root logging; we do it only when run as a script.
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s"
    )
    logger = logging.getLogger(__name__)
    valid, max_files = validate_and_max_files(args.dir)
    # If not valid exit with error.
    if not valid:
        logger.error("Invalid folder structure.")
        exit(1)
    logger.info(
        f"Structure valid: {valid}, Max non-hidden files in a subfolder: {max_files}"
    )
    target_per_folder = get_target_files(max_files)
    logger.info(f"Approximate to magnitude: {target_per_folder}")
    process_root_folder(
        root=args.dir, target_per_folder=target_per_folder, logger=logger
    )
