import sys
from pathlib import Path

# Ensure repository root is on sys.path so tests can import project modules
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train import get_target_files, validate_and_max_files


def test_get_target_files_examples():
    # basic examples documented
    assert get_target_files(1500) == 2000
    assert get_target_files(2000) == 3000
    assert get_target_files(999) == 1000
    assert get_target_files(11521) == 12000
    assert get_target_files(100) == 200
    assert get_target_files(10000) == 11000


def test_get_target_files_edge_cases():
    # non-positive values return unchanged as int
    assert get_target_files(0) == 0
    assert get_target_files(-5) == -5


def make_files(dirpath: Path, names):
    for n in names:
        p = dirpath / n
        p.write_text("x")


def test_validate_and_max_files_valid(tmp_path: Path):
    # root with two subfolders, one has 2 files, other has 3 (one hidden should be ignored)
    root = tmp_path / "root"
    sub1 = root / "sub1"
    sub2 = root / "sub2"
    sub1.mkdir(parents=True)
    sub2.mkdir(parents=True)

    make_files(sub1, ["a.jpg", "b.jpg"])
    make_files(sub2, ["c.jpg", "d.jpg", ".hidden"])

    valid, maximum = validate_and_max_files(str(root))
    assert valid is True
    assert maximum == 2


def test_validate_and_max_files_nested_invalid(tmp_path: Path):
    root = tmp_path / "root"
    sub = root / "sub"
    nested = sub / "nested"
    nested.mkdir(parents=True)
    # create a file inside nested
    (nested / "f.jpg").write_text("x")

    valid, maximum = validate_and_max_files(str(root))
    assert valid is False
    assert maximum is None


def test_validate_and_max_files_no_subfolders(tmp_path: Path):
    root = tmp_path / "root"
    root.mkdir()
    # no subfolders
    valid, maximum = validate_and_max_files(str(root))
    assert valid is False
    assert maximum is None


def test_validate_and_max_files_all_empty_subfolders(tmp_path: Path):
    root = tmp_path / "root"
    (root / "a").mkdir(parents=True)
    (root / "b").mkdir(parents=True)

    valid, maximum = validate_and_max_files(str(root))
    # current implementation treats no files as invalid
    assert valid is False
    assert maximum is None
