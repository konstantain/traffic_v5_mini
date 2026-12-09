import argparse
import shutil
import zipfile
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageFont

from src.validate_labels import (
    IMAGE_EXTENSIONS,
    load_classes,
    print_report,
    validate_dataset,
)

# Набор ярких цветов для разных классов
PALETTE = [
    "#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231",
    "#911eb4", "#46f0f0", "#f032e6", "#bcf60c", "#fabebe", "#008080",
]


def draw_boxes_on_image(
    image_path: Path,
    label_path: Path | None,
    class_names: list[str],
    output_path: Path,
) -> None:
    """Рисует рамки из YOLO-файла поверх картинки и сохраняет результат."""
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        width, height = img.size
        draw = ImageDraw.Draw(img)
        font = ImageFont.load_default()

        if label_path and label_path.exists():
            lines = label_path.read_text(encoding="utf-8").splitlines()
            for line in lines:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                class_id = int(parts[0])
                xc, yc, w, h = map(float, parts[1:])

                x1 = max(0.0, (xc - w / 2) * width)
                y1 = max(0.0, (yc - h / 2) * height)
                x2 = min(float(width), (xc + w / 2) * width)
                y2 = min(float(height), (yc + h / 2) * height)

                color = PALETTE[class_id % len(PALETTE)]
                label_text = (
                    class_names[class_id]
                    if 0 <= class_id < len(class_names)
                    else f"unknown_{class_id}"
                )

                draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
                draw.text((x1 + 3, max(0.0, y1 - 12)), label_text, fill=color, font=font)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(output_path)


def prepare_cvat_zip(dataset_dir: Path, output_zip: Path) -> None:
    """Упаковывает датасет в архив формата Ultralytics YOLO Detection 1.0 для CVAT."""
    images_dir = dataset_dir / "images"
    labels_dir = dataset_dir / "labels"
    class_names = load_classes(dataset_dir / "classes.txt")
    num_classes = len(class_names)

    image_files = sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    data_yaml = {
        "path": "./",
        "train": "train.txt",
        "names": {i: name for i, name in enumerate(class_names)},
    }

    train_lines = []
    skipped_bad_classes = 0
    clipped_boxes = 0

    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("data.yaml", yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True))

        for img_path in image_files:
            rel_img = f"images/train/{img_path.name}"
            train_lines.append(rel_img)
            zf.write(img_path, arcname=rel_img)

            lbl_path = labels_dir / f"{img_path.stem}.txt"
            cleaned_lines = []

            if lbl_path.exists():
                for line in lbl_path.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue
                    try:
                        cid = int(parts[0])
                        x, y, w, h = map(float, parts[1:])
                    except ValueError:
                        continue

                    if not (0 <= cid < num_classes):
                        skipped_bad_classes += 1
                        continue

                    x1 = max(0.0, min(1.0, x - w / 2))
                    y1 = max(0.0, min(1.0, y - h / 2))
                    x2 = max(0.0, min(1.0, x + w / 2))
                    y2 = max(0.0, min(1.0, y + h / 2))
                    nw, nh = x2 - x1, y2 - y1
                    if nw <= 0 or nh <= 0:
                        continue
                    nx, ny = (x1 + x2) / 2, (y1 + y2) / 2

                    if (nx, ny, nw, nh) != (x, y, w, h):
                        clipped_boxes += 1

                    cleaned_lines.append(f"{cid} {nx:.6f} {ny:.6f} {nw:.6f} {nh:.6f}")

            rel_lbl = f"labels/train/{img_path.stem}.txt"
            zf.writestr(rel_lbl, "\n".join(cleaned_lines))

        zf.writestr("train.txt", "\n".join(train_lines))

    print(f"Готово! Архив создан: {output_zip}")
    print(f"Упаковано картинок: {len(image_files)}")
    print(f"Поджато вылезших рамок: {clipped_boxes}")
    print(f"Удалено строк с битым class_id: {skipped_bad_classes}")


def import_cvat_zip(
    cvat_zip: Path,
    original_dir: Path,
    fixed_dir: Path,
) -> None:
    """Распаковывает разметку из CVAT, сверяет классы и собирает исправленный датасет."""
    if not cvat_zip.exists():
        raise FileNotFoundError(f"Не найден архив из CVAT: {cvat_zip}")

    expected_classes = load_classes(original_dir / "classes.txt")
    expected_name_to_id = {name: i for i, name in enumerate(expected_classes)}

    if fixed_dir.exists():
        shutil.rmtree(fixed_dir)
    (fixed_dir / "images").mkdir(parents=True, exist_ok=True)
    (fixed_dir / "labels").mkdir(parents=True, exist_ok=True)
    shutil.copy2(original_dir / "classes.txt", fixed_dir / "classes.txt")

    with zipfile.ZipFile(cvat_zip, "r") as zf:
        # 1. Ищем и читаем data.yaml из экспорта CVAT для сверки классов
        yaml_members = [m for m in zf.namelist() if Path(m).name == "data.yaml"]
        if not yaml_members:
            raise FileNotFoundError("В архиве из CVAT не найден data.yaml")

        cvat_cfg = yaml.safe_load(zf.read(yaml_members[0]).decode("utf-8"))
        raw_names = cvat_cfg.get("names", {})
        if isinstance(raw_names, list):
            cvat_names = {i: str(name) for i, name in enumerate(raw_names)}
        else:
            cvat_names = {int(k): str(v) for k, v in raw_names.items()}

        id_remap: dict[int, int] = {}
        remapped_count = 0
        print("Сверка ID классов (CVAT -> оригинал classes.txt):")
        for cvat_id, name in sorted(cvat_names.items()):
            if name not in expected_name_to_id:
                raise ValueError(f"Неизвестный класс '{name}' из CVAT! Нет в classes.txt")
            orig_id = expected_name_to_id[name]
            id_remap[cvat_id] = orig_id
            status = "OK" if cvat_id == orig_id else f"ПЕРЕНАЗНАЧЕН ({cvat_id} -> {orig_id})"
            if cvat_id != orig_id:
                remapped_count += 1
            print(f"  {name}: {status}")

        # 2. Собираем все .txt файлы разметки из папки labels/ внутри архива
        label_members = {}
        for member in zf.namelist():
            p = Path(member)
            if p.suffix.lower() == ".txt" and "labels" in p.parts:
                label_members[p.stem] = member

        # 3. Копируем все оригинальные картинки и переносим исправленные .txt
        orig_images = sorted(
            p for p in (original_dir / "images").iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )

        empty_count = 0
        for img_path in orig_images:
            shutil.copy2(img_path, fixed_dir / "images" / img_path.name)

            new_lines = []
            if img_path.stem in label_members:
                raw_text = zf.read(label_members[img_path.stem]).decode("utf-8")
                for line in raw_text.splitlines():
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue
                    old_id = int(parts[0])
                    new_id = id_remap[old_id]
                    new_lines.append(f"{new_id} {' '.join(parts[1:])}")

            if not new_lines:
                empty_count += 1

            out_lbl = fixed_dir / "labels" / f"{img_path.stem}.txt"
            out_lbl.write_text("\n".join(new_lines), encoding="utf-8")

    print(f"\nИсправленный датасет сохранен в: {fixed_dir}")
    print(f"Переназначено ID классов: {remapped_count}")
    print(f"Файлов без единой рамки (пустых): {empty_count}")

    # Сразу запускаем повторную валидацию
    result = validate_dataset(fixed_dir)
    print_report(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--make-cvat-zip", action="store_true")
    parser.add_argument("--import-cvat-zip", action="store_true")
    args = parser.parse_args()

    if args.make_cvat_zip:
        prepare_cvat_zip(Path("test_data/traffic_v5_mini"), Path("cvat_import.zip"))
    elif args.import_cvat_zip:
        import_cvat_zip(
            Path("cvat_export.zip"),
            Path("test_data/traffic_v5_mini"),
            Path("data/raw/traffic_v5_mini_fixed"),
        )