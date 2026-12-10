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

**Linux / macOS:**
Bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
2. Подготовка и проверка данных
Что было исправлено во входной выборке
Первичный прогон validate_labels.py выявил в test_data/traffic_v5_mini/:
10 изображений без файлов разметки;
2 строки с несуществующим class_id=11 (допустимо 0..10);
4 рамки, выходящие за границы [0, 1].
Выборка была проверена и доразмечена в CVAT, после чего повторно провалидирована со сверкой ID классов и сохранена в data/raw/traffic_v5_mini_fixed/.