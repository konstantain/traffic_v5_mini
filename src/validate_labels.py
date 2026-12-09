import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path
from PIL import Image

# Какие форматы картинок считаем нормальными
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class ValidationResult:
    """Контейнер для сбора статистики и всех найденных ошибок."""
    total_images: int = 0
    total_labels: int = 0
    num_classes: int = 0
    class_names: list[str] = field(default_factory=list)
    broken_images: list[str] = field(default_factory=list)
    missing_labels: list[str] = field(default_factory=list)
    orphan_labels: list[str] = field(default_factory=list)
    empty_labels: list[str] = field(default_factory=list)
    label_errors: list[str] = field(default_factory=list)
    valid_pairs: list[tuple[Path, Path]] = field(default_factory=list)

    @property
    def has_errors(self) -> bool:
        return bool(
            self.broken_images
            or self.missing_labels
            or self.orphan_labels
            or self.label_errors
        )


def load_classes(classes_path: Path) -> list[str]:
    """Читает список классов из classes.txt."""
    if not classes_path.exists():
        raise FileNotFoundError(f"Не найден файл классов: {classes_path}")

    lines = classes_path.read_text(encoding="utf-8").splitlines()
    classes = [line.strip() for line in lines if line.strip()]
    if not classes:
        raise ValueError(f"Файл классов пустой: {classes_path}")
    return classes


def is_image_valid(image_path: Path) -> tuple[bool, str]:
    """Проверяет, что файл картинки не пустой и реально открывается."""
    if image_path.stat().st_size == 0:
        return False, "файл весит 0 байт"
    try:
        with Image.open(image_path) as img:
            img.verify()
        with Image.open(image_path) as img:
            img.load()
        return True, ""
    except Exception as exc:
        return False, f"не удалось открыть картинку ({exc})"


def validate_label_line(line: str, num_classes: int) -> list[str]:
    """Проверяет одну строчку из YOLO-разметки: 'class_id x y w h'."""
    errors = []
    parts = line.strip().split()

    if len(parts) != 5:
        return [f"ожидалось 5 значений, найдено {len(parts)}: '{line.strip()}'"]

    # 1. Проверяем class_id (должно быть целое число от 0 до num_classes - 1)
    try:
        class_id = int(parts[0])
    except ValueError:
        errors.append(f"class_id не целое число: '{parts[0]}'")
        class_id = None

    if class_id is not None and not (0 <= class_id < num_classes):
        errors.append(f"неизвестный class_id={class_id} (допустимо 0..{num_classes - 1})")

    # 2. Проверяем 4 координаты (x_center, y_center, width, height)
    coords = []
    for name, raw_val in zip(["x", "y", "w", "h"], parts[1:]):
        try:
            val = float(raw_val)
            if not math.isfinite(val):
                errors.append(f"координата {name} не является конечным числом: '{raw_val}'")
                return errors
            coords.append(val)
        except ValueError:
            errors.append(f"координата {name} не является числом: '{raw_val}'")
            return errors

    x, y, w, h = coords

    if not (0.0 <= x <= 1.0):
        errors.append(f"x={x} вне диапазона [0, 1]")
    if not (0.0 <= y <= 1.0):
        errors.append(f"y={y} вне диапазона [0, 1]")
    if not (0.0 < w <= 1.0):
        errors.append(f"ширина w={w} должна быть в диапазоне (0, 1]")
    if not (0.0 < h <= 1.0):
        errors.append(f"высота h={h} должна быть в диапазоне (0, 1]")

    # 3. Проверяем, что рамка не вылезает за края картинки (с крошечным допуском на округление)
    eps = 1e-5
    if (x - w / 2) < -eps or (x + w / 2) > 1.0 + eps:
        errors.append(f"рамка вылезает за горизонтальные границы (x={x}, w={w})")
    if (y - h / 2) < -eps or (y + h / 2) > 1.0 + eps:
        errors.append(f"рамка вылезает за вертикальные границы (y={y}, h={h})")

    return errors


def validate_dataset(dataset_dir: Path) -> ValidationResult:
    """Проверяет всю папку с датасетом (images/, labels/, classes.txt)."""
    images_dir = dataset_dir / "images"
    labels_dir = dataset_dir / "labels"
    classes_path = dataset_dir / "classes.txt"

    if not images_dir.exists() or not labels_dir.exists():
        raise FileNotFoundError(
            f"В папке {dataset_dir} должны быть подпапки 'images' и 'labels'"
        )

    class_names = load_classes(classes_path)
    num_classes = len(class_names)

    image_files = sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    label_files = sorted(
        p for p in labels_dir.iterdir()
        if p.is_file() and p.suffix.lower() == ".txt"
    )

    result = ValidationResult(
        total_images=len(image_files),
        total_labels=len(label_files),
        num_classes=num_classes,
        class_names=class_names,
    )

    image_stems = {p.stem for p in image_files}

    # Ищем лишние .txt файлы, для которых нет картинки
    for lbl_path in label_files:
        if lbl_path.stem not in image_stems:
            result.orphan_labels.append(lbl_path.name)

    # Проверяем каждую картинку и ее .txt
    for img_path in image_files:
        img_ok, img_err = is_image_valid(img_path)
        if not img_ok:
            result.broken_images.append(f"{img_path.name}: {img_err}")

        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            result.missing_labels.append(img_path.name)
            continue

        lines = lbl_path.read_text(encoding="utf-8").splitlines()
        non_empty_lines = [ln for ln in lines if ln.strip()]

        if not non_empty_lines:
            result.empty_labels.append(lbl_path.name)
            if img_ok:
                result.valid_pairs.append((img_path, lbl_path))
            continue

        file_has_error = False
        for line_num, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            line_errs = validate_label_line(line, num_classes)
            for err in line_errs:
                result.label_errors.append(f"{lbl_path.name} (строка {line_num}): {err}")
                file_has_error = True

        if img_ok and not file_has_error:
            result.valid_pairs.append((img_path, lbl_path))

    return result


def print_report(result: ValidationResult) -> None:
    """Красиво печатает результат проверки в консоль."""
    print("=" * 60)
    print("ОТЧЕТ ПРОВЕРКИ ДАТАСЕТА")
    print("=" * 60)
    print(f"Классов (classes.txt): {result.num_classes}")
    print(f"Картинок найдено:      {result.total_images}")
    print(f"Файлов разметки (.txt):{result.total_labels}")
    print(f"Полностью валидных пар:{len(result.valid_pairs)}")
    print("-" * 60)

    def show_section(title: str, items: list[str]) -> None:
        print(f"\n[{title}] ({len(items)}):")
        if not items:
            print("  Ошибок нет.")
        else:
            for item in items:
                print(f"  - {item}")

    show_section("Битые картинки", result.broken_images)
    show_section("Картинки без файла разметки", result.missing_labels)
    show_section("Лишние .txt без картинки", result.orphan_labels)
    show_section("Пустые файлы разметки (предупреждение)", result.empty_labels)
    show_section("Ошибки внутри файлов разметки", result.label_errors)
    print("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(description="Валидация картинок и YOLO-разметки")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("test_data/traffic_v5_mini"),
        help="Путь к папке с датасетом",
    )
    args = parser.parse_args()

    result = validate_dataset(args.input)
    print_report(result)


if __name__ == "__main__":
    main()