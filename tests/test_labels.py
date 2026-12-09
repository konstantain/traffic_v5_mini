from pathlib import Path
from PIL import Image

from src.validate_labels import validate_dataset, validate_label_line


def test_valid_label_line():
    errors = validate_label_line("1 0.5 0.5 0.2 0.3", num_classes=11)
    assert errors == []


def test_unknown_and_negative_class_id():
    assert validate_label_line("11 0.5 0.5 0.2 0.3", num_classes=11) != []
    assert validate_label_line("-1 0.5 0.5 0.2 0.3", num_classes=11) != []


def test_wrong_columns_count():
    assert validate_label_line("1 0.5 0.5 0.2", num_classes=11) != []
    assert validate_label_line("1 0.5 0.5 0.2 0.3 0.9", num_classes=11) != []


def test_out_of_bounds_and_zero_size():
    # Координата > 1.0
    assert validate_label_line("1 1.2 0.5 0.2 0.3", num_classes=11) != []
    # Центр 0.95 + половина ширины 0.1 = 1.05 (рамка вылезает за край)
    assert validate_label_line("1 0.95 0.5 0.2 0.3", num_classes=11) != []
    # Нулевая ширина
    assert validate_label_line("1 0.5 0.5 0.0 0.3", num_classes=11) != []


def test_validate_dataset_detects_issues(tmp_path: Path):
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()

    (tmp_path / "classes.txt").write_text("bicycle\ncar\n", encoding="utf-8")

    # 1. Валидная пара
    Image.new("RGB", (32, 32)).save(images_dir / "good.jpg")
    (labels_dir / "good.txt").write_text("1 0.5 0.5 0.4 0.4\n", encoding="utf-8")

    # 2. Картинка без разметки
    Image.new("RGB", (32, 32)).save(images_dir / "no_label.jpg")

    # 3. Битая картинка (0 байт) + разметка с неверным классом
    (images_dir / "broken.jpg").write_bytes(b"")
    (labels_dir / "broken.txt").write_text("5 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    result = validate_dataset(tmp_path)

    assert len(result.valid_pairs) == 1
    assert result.valid_pairs[0][0].name == "good.jpg"
    assert result.missing_labels == ["no_label.jpg"]
    assert len(result.broken_images) == 1
    assert len(result.label_errors) == 1