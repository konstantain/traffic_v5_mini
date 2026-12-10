# Тестовое задание: CV-эксперимент (Ultralytics YOLO + TensorBoard)

Воспроизводимый пайплайн подготовки данных, валидации YOLO-разметки и запуска эксперимента детекции объектов с логированием метрик, графиков и предсказаний в TensorBoard.

## Структура проекта

- `test_data/traffic_v5_mini/` — исходная мини-выборка (40 изображений, 11 классов).
- `data/raw/traffic_v5_mini_fixed/` — исправленная после проверки в CVAT копия выборки (40/40 валидных пар).
- `configs/yolo.yaml` — конфигурация обучения модели.
- `src/validate_labels.py` — проверка целостности изображений и корректности YOLO-разметки.
- `src/prepare_dataset.py` — валидация, сплит `train/val/test`, генерация `dataset.yaml`, примеров визуализации, отчета и `manifest.sha256`.
- `src/tensorboard_logger.py` — обертка над `SummaryWriter` для логирования метрик, метаданных и изображений.
- `src/run_experiment.py` — CLI-скрипт запуска обучения YOLO с коллбэками для TensorBoard.
- `reports/` — отчет по датасету (`dataset_report.md`), примеры с рамками (`samples/`) и контрольные суммы (`manifest.sha256`).
- `tests/` — юнит-тесты валидации разметки и воспроизводимости сплита.

## 1. Установка из чистого окружения

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Подготовка и проверка данных

### Что было исправлено во входной выборке
Первичный прогон `validate_labels.py` выявил в `test_data/traffic_v5_mini/`:
- 10 изображений без файлов разметки;
- 2 строки с несуществующим `class_id=11` (допустимо `0..10`);
- 4 рамки, выходящие за границы `[0, 1]`.

Выборка была проверена и доразмечена в CVAT, после чего повторно провалидирована со сверкой ID классов и сохранена в `data/raw/traffic_v5_mini_fixed/`.

### Команды запуска
Валидация данных:
```bash
python -m src.validate_labels --input data/raw/traffic_v5_mini_fixed
```

Сборка `train/val/test`, отчета, сэмплов и `manifest.sha256`:
```bash
python -m src.prepare_dataset --input data/raw/traffic_v5_mini_fixed --output data/processed --seed 42
```

Запуск юнит-тестов:
```bash
python -m pytest -v
```

## 3. Запуск эксперимента YOLO

Быстрая проверка всего пайплайна (`--dry-run`, 1 эпоха):
```bash
python -m src.run_experiment \
  --config configs/yolo.yaml \
  --data data/processed/dataset.yaml \
  --dry-run
```

Короткий запуск обучения (параметры из `configs/yolo.yaml`, 5 эпох):
```bash
python -m src.run_experiment \
  --config configs/yolo.yaml \
  --data data/processed/dataset.yaml
```

## 4. Просмотр результатов в TensorBoard

```bash
tensorboard --logdir runs
```
После запуска открыть в браузере `http://localhost:6006/`.

### Состав логов TensorBoard
Для каждого запуска создается отдельная папка в `runs/` (`dry_run_YYYYMMDD_HHMMSS` или `exp_YYYYMMDD_HHMMSS`). Внутри сохраняются:
- **SCALARS:**
  - `loss/train_box_loss`, `loss/train_cls_loss`, `loss/train_dfl_loss`, `loss/train_total` — потери на обучении по эпохам;
  - `loss/val_box_loss`, `loss/val_cls_loss`, `loss/val_dfl_loss` — потери на валидации;
  - `metrics/precision`, `metrics/recall`, `metrics/mAP_0.5`, `metrics/mAP_0.5_0.95` — метрики детекции по эпохам;
  - `train/lr` — текущий learning rate.
- **IMAGES:**
  - `evaluation/confusion_matrix` и `evaluation/confusion_matrix_normalized` — матрицы ошибок;
  - `predictions/val_batch0` — предсказания на валидационном батче;
  - `predictions/test_sample_0..3` — примеры предсказаний обученной модели на `test`-выборке.
- **TEXT:**
  - `meta/experiment_info` — параметры конфигурации из YAML/CLI, хеш коммита Git и SHA-256 версия датасета;
  - `meta/checkpoints` — путь к сохраненным чекпоинтам (`weights/best.pt`, `weights/last.pt`).
- **HPARAMS:** сводка гиперпараметров и итоговых метрик запуска.
