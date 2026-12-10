import hashlib
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from torch.utils.tensorboard import SummaryWriter


def get_git_commit() -> str:
    """Возвращает короткий хеш текущего коммита Git для воспроизводимости."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return f"{commit}{'-dirty' if dirty else ''}"
    except Exception:
        return "unknown"


def get_dataset_version(data_yaml_path: Path, manifest_path: Path = Path("reports/manifest.sha256")) -> str:
    """Берет хеш датасета из manifest.sha256 или от самого dataset.yaml."""
    target = manifest_path if manifest_path.exists() else data_yaml_path
    if not target.exists():
        return "unknown"
    return hashlib.sha256(target.read_bytes()).hexdigest()[:16]


class ExperimentTBLogger:
    """Обертка над TensorBoard SummaryWriter для логирования YOLO-эксперимента."""

    def __init__(self, log_dir: Path) -> None:
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(self.log_dir))

    def log_metadata(
        self,
        config: dict[str, Any],
        data_yaml: Path,
        dry_run: bool,
    ) -> dict[str, str]:
        """Логирует параметры запуска, версию кода (git) и версию датасета."""
        git_commit = get_git_commit()
        dataset_ver = get_dataset_version(data_yaml)

        meta = {
            "git_commit": git_commit,
            "dataset_sha256_prefix": dataset_ver,
            "data_yaml": data_yaml.as_posix(),
            "dry_run": str(dry_run),
        }

        lines = ["### Параметры эксперимента", "```yaml"]
        for k, v in config.items():
            lines.append(f"{k}: {v}")
        lines.append("```")
        lines.append("### Версии")
        for k, v in meta.items():
            lines.append(f"- **{k}:** `{v}`")

        self.writer.add_text("meta/experiment_info", "\n".join(lines), global_step=0)
        self.writer.flush()
        return meta

    def log_epoch_metrics(
        self,
        epoch: int,
        train_losses: dict[str, float],
        val_metrics: dict[str, float],
        lr: float | None = None,
    ) -> None:
        """Пишет лоссы и метрики качества после каждой эпохи."""
        total_train_loss = 0.0
        for key, value in train_losses.items():
            val = float(value)
            clean_name = key.replace("train/", "")
            self.writer.add_scalar(f"loss/train_{clean_name}", val, epoch)
            total_train_loss += val

        if train_losses:
            self.writer.add_scalar("loss/train_total", total_train_loss, epoch)

        for key, value in val_metrics.items():
            val = float(value)
            lower = key.lower()
            if "val/" in lower:
                clean_name = key.replace("val/", "")
                self.writer.add_scalar(f"loss/val_{clean_name}", val, epoch)
            elif "precision" in lower:
                self.writer.add_scalar("metrics/precision", val, epoch)
            elif "recall" in lower:
                self.writer.add_scalar("metrics/recall", val, epoch)
            elif "map50-95" in lower:
                self.writer.add_scalar("metrics/mAP_0.5_0.95", val, epoch)
            elif "map50" in lower:
                self.writer.add_scalar("metrics/mAP_0.5", val, epoch)

        if lr is not None:
            self.writer.add_scalar("train/lr", float(lr), epoch)

        self.writer.flush()

    def log_image_file(self, tag: str, image_path: Path, step: int = 0) -> None:
        """Загружает картинку с диска (например confusion_matrix.png) в TensorBoard."""
        if not image_path.exists():
            return
        with Image.open(image_path) as img:
            arr = np.asarray(img.convert("RGB"))
        self.writer.add_image(tag, arr, global_step=step, dataformats="HWC")

    def log_image_array(self, tag: str, rgb_array: np.ndarray, step: int = 0) -> None:
        """Загружает готовую картинку (numpy RGB массив) в TensorBoard."""
        self.writer.add_image(tag, rgb_array, global_step=step, dataformats="HWC")

    def log_hparams(self, config: dict[str, Any], final_metrics: dict[str, float]) -> None:
        """Сохраняет таблицу гиперпараметров и итоговых метрик во вкладку HPARAMS."""
        clean_hparams = {
            k: v for k, v in config.items()
            if isinstance(v, (int, float, str, bool))
        }
        clean_metrics = {}
        for k, v in final_metrics.items():
            lower = k.lower()
            if "precision" in lower:
                clean_metrics["hparam/precision"] = float(v)
            elif "recall" in lower:
                clean_metrics["hparam/recall"] = float(v)
            elif "map50-95" in lower:
                clean_metrics["hparam/mAP_0.5_0.95"] = float(v)
            elif "map50" in lower:
                clean_metrics["hparam/mAP_0.5"] = float(v)

        if clean_hparams and clean_metrics:
            self.writer.add_hparams(clean_hparams, clean_metrics, run_name=".")

    def close(self) -> None:
        self.writer.flush()
        self.writer.close()