import argparse
import hashlib
import random
import shutil
from collections import Counter
from pathlib import Path

import yaml

from src.utils import draw_boxes_on_image
from src.validate_labels import ValidationResult, validate_dataset


def split_pairs(
    pairs: list[tuple[Path, Path]],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[tuple[Path, Path]]]:
    """Детерминированно делит пары (картинка, разметка) на train/val/test."""
    if not pairs:
        raise ValueError("Нет валидных пар (картинка + разметка) для разбиения.")
    if train_ratio <= 0 or val_ratio <= 0 or (train_ratio + val_ratio) >= 1.0:
        raise ValueError("Сумма train_ratio и val_ratio должна быть меньше 1.0.")

    # Сортируем по имени файла до перемешивания, чтобы на любой ОС был один результат
    sorted_pairs = sorted(pairs, key=lambda item: item[0].name)
    rng = random.Random(seed)
    rng.shuffle(sorted_pairs)

    total = len(sorted_pairs)
    n_train = int(total * train_ratio)
    n_val = int(total * val_ratio)

    # Страховка для совсем маленьких выборок
    if total >= 3:
        n_train = max(1, n_train)
        n_val = max(1, n_val)
        if n_train + n_val >= total:
            n_train = total - 2
            n_val = 1

    return {
        "train": sorted_pairs[:n_train],
        "val": sorted_pairs[n_train : n_train + n_val],
        "test": sorted_pairs[n_train + n_val :],
    }


def compute_sha256(file_path: Path) -> str:
    """Считает SHA-256 хеш файла."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def write_manifest(output_dir: Path, manifest_path: Path) -> None:
    """Создает manifest.sha256 для всех итоговых файлов в output_dir."""
    files = sorted(
        p for p in output_dir.rglob("*")
        if p.is_file() and p.name != ".gitkeep"
    )
    lines = []
    for file_path in files:
        digest = compute_sha256(file_path)
        rel_path = file_path.as_posix()
        lines.append(f"{digest}  {rel_path}")

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def count_objects_by_class(
    pairs: list[tuple[Path, Path]],
    num_classes: int,
) -> Counter:
    """Считает количество объектов каждого класса в наборе файлов."""
    counts: Counter = Counter()
    for _, lbl_path in pairs:
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) == 5:
                cid = int(parts[0])
                if 0 <= cid < num_classes:
                    counts[cid] += 1
    return counts


def write_report(
    report_path: Path,
    input_dir: Path,
    output_dir: Path,
    seed: int,
    validation: ValidationResult,
    splits: dict[str, list[tuple[Path, Path]]],
) -> None:
    """Формирует краткий Markdown-отчет со статистикой датасета."""
    split_counts = {
        name: count_objects_by_class(pairs, validation.num_classes)
        for name, pairs in splits.items()
    }

    lines = [
        "# Отчет по подготовке датасета",
        "",
        "## Общая информация",
        f"- **Входная папка:** `{input_dir.as_posix()}`",
        f"- **Выходная папка:** `{output_dir.as_posix()}`",
        f"- **Seed разбиения:** `{seed}`",
        f"- **Найдено изображений:** {validation.total_images}",
        f"- **Найдено файлов разметки:** {validation.total_labels}",
        f"- **Валидных пар (вошло в датасет):** {len(validation.valid_pairs)}",
        f"- **Количество классов:** {validation.num_classes}",
        "",
        "## Результаты валидации входа",
        f"- Битые изображения: {len(validation.broken_images)}",
        f"- Изображения без разметки: {len(validation.missing_labels)}",
        f"- Лишние `.txt` без изображения: {len(validation.orphan_labels)}",
        f"- Пустые `.txt` (без объектов): {len(validation.empty_labels)}",
        f"- Ошибки строк разметки: {len(validation.label_errors)}",
        "",
        "## Разбиение на выборки",
        "",
        "| Сплит | Изображений | Объектов (боксов) |",
        "| --- | ---: | ---: |",
    ]

    for split_name in ("train", "val", "test"):
        n_imgs = len(splits[split_name])
        n_objs = sum(split_counts[split_name].values())
        lines.append(f"| `{split_name}` | {n_imgs} | {n_objs} |")

    lines.extend([
        "",
        "## Распределение классов",
        "",
        "| ID | Класс | train | val | test | Всего |",
        "| ---: | --- | ---: | ---: | ---: | ---: |",
    ])

    for cid, cname in enumerate(validation.class_names):
        tr = split_counts["train"][cid]
        va = split_counts["val"][cid]
        te = split_counts["test"][cid]
        tot = tr + va + te
        lines.append(f"| {cid} | `{cname}` | {tr} | {va} | {te} | {tot} |")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def prepare_dataset(
    input_dir: Path,
    output_dir: Path,
    reports_dir: Path,
    seed: int = 42,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    num_samples: int = 6,
) -> None:
    """Полный пайплайн: валидация, сплит, dataset.yaml, сэмплы, отчет и manifest."""
    validation = validate_dataset(input_dir)
    if not validation.valid_pairs:
        raise RuntimeError(f"Во входной папке {input_dir} не найдено ни одной валидной пары!")

    splits = split_pairs(
        validation.valid_pairs,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )

    # Очищаем прошлые подпапки в data/processed, не трогая .gitkeep
    output_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("images", "labels"):
        sub_path = output_dir / sub
        if sub_path.exists():
            shutil.rmtree(sub_path)
    dataset_yaml_path = output_dir / "dataset.yaml"
    if dataset_yaml_path.exists():
        dataset_yaml_path.unlink()

    # Копируем файлы по сплитам
    for split_name, pairs in splits.items():
        img_out_dir = output_dir / "images" / split_name
        lbl_out_dir = output_dir / "labels" / split_name
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

        for img_path, lbl_path in pairs:
            shutil.copy2(img_path, img_out_dir / img_path.name)
            shutil.copy2(lbl_path, lbl_out_dir / lbl_path.name)

    # Генерируем dataset.yaml (без абсолютных путей!)
    dataset_cfg = {
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": validation.num_classes,
        "names": {i: name for i, name in enumerate(validation.class_names)},
    }
    dataset_yaml_path.write_text(
        yaml.safe_dump(dataset_cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    # Сохраняем примеры изображений с нарисованными рамками
    samples_dir = reports_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    for item in samples_dir.iterdir():
        if item.is_file() and item.name != ".gitkeep":
            item.unlink()

    sample_candidates = []
    for split_name in ("train", "val", "test"):
        for img_path, lbl_path in splits[split_name][:2]:
            sample_candidates.append((split_name, img_path, lbl_path))

    for split_name, img_path, lbl_path in sample_candidates[:num_samples]:
        out_sample = samples_dir / f"{split_name}_{img_path.stem}.jpg"
        draw_boxes_on_image(img_path, lbl_path, validation.class_names, out_sample)

    # Пишем отчет и manifest.sha256
    write_report(
        reports_dir / "dataset_report.md",
        input_dir=input_dir,
        output_dir=output_dir,
        seed=seed,
        validation=validation,
        splits=splits,
    )
    write_manifest(output_dir, reports_dir / "manifest.sha256")

    print("Датасет успешно подготовлен!")
    print(f"  train: {len(splits['train'])} | val: {len(splits['val'])} | test: {len(splits['test'])}")
    print(f"  Конфиг:  {dataset_yaml_path}")
    print(f"  Отчет:   {reports_dir / 'dataset_report.md'}")
    print(f"  Сэмплы:  {samples_dir}")
    print(f"  Хеши:    {reports_dir / 'manifest.sha256'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Подготовка датасета для Ultralytics YOLO")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/traffic_v5_mini_fixed"),
        help="Путь к исходному или исправленному датасету",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed"),
        help="Папка для сохранения train/val/test",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=Path("reports"),
        help="Папка для отчетов, примеров и manifest.sha256",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed для воспроизводимого сплита")
    args = parser.parse_args()

    prepare_dataset(
        input_dir=args.input,
        output_dir=args.output,
        reports_dir=args.reports_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
