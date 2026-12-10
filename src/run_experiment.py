import argparse
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import yaml
from ultralytics import YOLO

from src.tensorboard_logger import ExperimentTBLogger


def load_config(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"Не найден файл конфига: {config_path}")
    return yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}


def resolve_device(device_cfg: str) -> str:
    if str(device_cfg).lower() == "auto":
        return "0" if torch.cuda.is_available() else "cpu"
    return str(device_cfg)


def main() -> None:
    parser = argparse.ArgumentParser(description="Запуск эксперимента Ultralytics YOLO + TensorBoard")
    parser.add_argument("--config", type=Path, default=Path("configs/yolo.yaml"))
    parser.add_argument("--data", type=Path, default=Path("data/processed/dataset.yaml"))
    parser.add_argument("--epochs", type=int, default=None, help="Переопределить число эпох")
    parser.add_argument("--imgsz", type=int, default=None, help="Переопределить размер картинки")
    parser.add_argument("--batch", type=int, default=None, help="Переопределить размер батча")
    parser.add_argument("--device", type=str, default=None, help="Устройство: cpu или 0")
    parser.add_argument("--run-name", type=str, default=None, help="Имя папки запуска в runs/")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Быстрый тестовый прогон (1 эпоха) для проверки всего пайплайна",
    )
    args = parser.parse_args()

    if not args.data.exists():
        raise FileNotFoundError(
            f"Не найден {args.data}. Сначала запусти: python -m src.prepare_dataset"
        )

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.imgsz is not None:
        cfg["imgsz"] = args.imgsz
    if args.batch is not None:
        cfg["batch"] = args.batch
    if args.device is not None:
        cfg["device"] = args.device

    if args.dry_run:
        cfg["epochs"] = 1
        cfg["imgsz"] = min(int(cfg.get("imgsz", 320)), 320)

    device = resolve_device(cfg.get("device", "auto"))
    runs_root = Path(cfg.get("runs_dir", "runs"))
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = "dry_run" if args.dry_run else "exp"
    run_name = args.run_name or f"{prefix}_{timestamp}"
    run_dir = runs_root / run_name

    print("=" * 60)
    print(f"Старт эксперимента: {run_name}")
    print(f"Устройство: {device} | Эпох: {cfg['epochs']} | Dry-run: {args.dry_run}")
    print(f"Папка результатов: {run_dir}")
    print("=" * 60)

    tb_logger = ExperimentTBLogger(run_dir)
    meta = tb_logger.log_metadata(cfg, args.data, dry_run=args.dry_run)
    print(f"Git commit: {meta['git_commit']} | Dataset hash: {meta['dataset_sha256_prefix']}")

    model = YOLO(cfg.get("model", "yolo11n.pt"))

    # Коллбэк: срабатывает в конце каждой эпохи и пишет метрики в наш SummaryWriter
    def on_fit_epoch_end(trainer: Any) -> None:
        epoch_num = trainer.epoch + 1
        train_losses = {}
        if trainer.tloss is not None:
            train_losses = trainer.label_loss_items(trainer.tloss, prefix="train")

        lr = None
        if trainer.optimizer and trainer.optimizer.param_groups:
            lr = trainer.optimizer.param_groups[0].get("lr")

        tb_logger.log_epoch_metrics(
            epoch=epoch_num,
            train_losses=train_losses,
            val_metrics=trainer.metrics or {},
            lr=lr,
        )

    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

    last_metrics: dict[str, float] = {}
    try:
        # Обучаем модель (абсолютный путь к project гарантирует сохранение ровно в runs/<run_name>)
        model.train(
            data=str(args.data.resolve()),
            epochs=int(cfg["epochs"]),
            imgsz=int(cfg.get("imgsz", 320)),
            batch=int(cfg.get("batch", 4)),
            lr0=float(cfg.get("lr0", 0.01)),
            seed=int(cfg.get("seed", 42)),
            workers=int(cfg.get("workers", 0)),
            device=device,
            project=str(runs_root.resolve()),
            name=run_name,
            exist_ok=True,
            plots=True,
            save=True,
            verbose=True,
        )

        # Логируем матрицу ошибок и валидационные предсказания, которые построила YOLO
        final_step = int(cfg["epochs"])
        tb_logger.log_image_file("evaluation/confusion_matrix", run_dir / "confusion_matrix.png", step=final_step)
        tb_logger.log_image_file(
            "evaluation/confusion_matrix_normalized",
            run_dir / "confusion_matrix_normalized.png",
            step=final_step,
        )
        tb_logger.log_image_file("predictions/val_batch0", run_dir / "val_batch0_pred.jpg", step=final_step)

        # Прогоняем лучшую (или последнюю) модель на test-сплите и пишем примеры в TensorBoard
        best_ckpt = run_dir / "weights" / "best.pt"
        ckpt_to_eval = best_ckpt if best_ckpt.exists() else (run_dir / "weights" / "last.pt")

        if ckpt_to_eval.exists():
            data_cfg = yaml.safe_load(args.data.read_text(encoding="utf-8"))
            test_rel = data_cfg.get("test", "images/test")
            test_dir = args.data.resolve().parent / test_rel
            if test_dir.exists():
                test_images = sorted(p for p in test_dir.iterdir() if p.is_file())[:4]
                if test_images:
                    eval_model = YOLO(str(ckpt_to_eval))
                    preds = eval_model.predict(
                        source=[str(p) for p in test_images],
                        imgsz=int(cfg.get("imgsz", 320)),
                        device=device,
                        save=True,
                        project=str(run_dir.resolve()),
                        name="test_predictions",
                        exist_ok=True,
                        verbose=False,
                    )
                    for idx, pred in enumerate(preds):
                        # pred.plot() возвращает BGR-картинку, переворачиваем в RGB
                        rgb_img = pred.plot()[:, :, ::-1].copy()
                        tb_logger.log_image_array(f"predictions/test_sample_{idx}", rgb_img, step=final_step)

            tb_logger.writer.add_text(
                "meta/checkpoints",
                f"Сохранен чекпоинт: `{(run_dir / 'weights').as_posix()}`",
                global_step=final_step,
            )

        if model.trainer and model.trainer.metrics:
            last_metrics = {k: float(v) for k, v in model.trainer.metrics.items()}
            tb_logger.log_hparams(cfg, last_metrics)

    finally:
        tb_logger.close()

    print("\nЭксперимент завершен!")
    print(f"Логи TensorBoard сохранены в: {run_dir}")
    print("Для просмотра введи: tensorboard --logdir runs")


if __name__ == "__main__":
    main()