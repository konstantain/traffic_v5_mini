from pathlib import Path
import yaml
from PIL import Image

from src.prepare_dataset import prepare_dataset, split_pairs


def _make_dummy_pairs(n: int) -> list[tuple[Path, Path]]:
    return [(Path(f"img_{i:02d}.jpg"), Path(f"img_{i:02d}.txt")) for i in range(n)]


def test_split_no_overlap_and_exact_counts():
    pairs = _make_dummy_pairs(20)
    splits = split_pairs(pairs, train_ratio=0.7, val_ratio=0.15, seed=42)

    assert len(splits["train"]) == 14
    assert len(splits["val"]) == 3
    assert len(splits["test"]) == 3

    train_names = {p[0].name for p in splits["train"]}
    val_names = {p[0].name for p in splits["val"]}
    test_names = {p[0].name for p in splits["test"]}

    # Проверяем, что выборки вообще не пересекаются
    assert train_names.isdisjoint(val_names)
    assert train_names.isdisjoint(test_names)
    assert val_names.isdisjoint(test_names)


def test_split_reproducible_with_same_seed():
    pairs = _make_dummy_pairs(20)
    splits_a = split_pairs(pairs, seed=42)
    splits_b = split_pairs(pairs, seed=42)
    splits_c = split_pairs(pairs, seed=99)

    assert splits_a["train"] == splits_b["train"]
    assert splits_a["val"] == splits_b["val"]
    assert splits_a["train"] != splits_c["train"]


def test_prepare_dataset_creates_all_artifacts(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    (raw_dir / "images").mkdir(parents=True)
    (raw_dir / "labels").mkdir(parents=True)
    (raw_dir / "classes.txt").write_text("bicycle\ncar\n", encoding="utf-8")

    for i in range(10):
        Image.new("RGB", (64, 64)).save(raw_dir / "images" / f"img_{i}.jpg")
        (raw_dir / "labels" / f"img_{i}.txt").write_text("1 0.5 0.5 0.3 0.3\n", encoding="utf-8")

    out_dir = tmp_path / "processed"
    rep_dir = tmp_path / "reports"

    prepare_dataset(raw_dir, out_dir, rep_dir, seed=42)

    assert (out_dir / "dataset.yaml").exists()
    assert (rep_dir / "dataset_report.md").exists()
    assert (rep_dir / "manifest.sha256").exists()

    cfg = yaml.safe_load((out_dir / "dataset.yaml").read_text(encoding="utf-8"))
    assert cfg["nc"] == 2
    assert not Path(cfg["train"]).is_absolute()

    # Проверяем, что для каждой картинки в сплитах есть свой .txt
    for split_name in ("train", "val", "test"):
        imgs = list((out_dir / "images" / split_name).glob("*.jpg"))
        lbls = list((out_dir / "labels" / split_name).glob("*.txt"))
        assert len(imgs) > 0
        assert {p.stem for p in imgs} == {p.stem for p in lbls}