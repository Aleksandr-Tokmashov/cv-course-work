# Детекция колосьев пшеницы на полевых снимках

Курсовой проект по самостоятельной реализации одноэтапного детектора FCOS для обнаружения колосьев на изображениях GWHD 2021. Модель возвращает координаты рамок, уверенность детекции и число найденных объектов.

## Что реализовано

- Собственный компактный residual backbone (`TinyResidualBackbone`).
- Feature Pyramid Network P3–P7.
- Три головы FCOS: класс, расстояния до сторон рамки LTRB и centerness.
- Самостоятельные назначение точек разметке, focal loss, IoU loss и centerness loss.
- Декодирование рамок и NMS.
- Обучение с сохранением лучшего и последнего checkpoint, продолжением обучения и логированием в MLflow.
- Оценка качества, визуальные примеры и подбор confidence threshold.
- FastAPI-сервис для инференса.
- Docker Compose для подготовки данных, обучения, трекинга экспериментов и запуска API.

Дополнительно проведён отдельный transfer learning эксперимент с готовым backbone ResNet-18 и весами ImageNet. FCOS-головы, FPN, назначение точек, функции потерь и постобработка остались реализацией проекта.

## Структура

```text
src/wheat_fcos/
  model.py       Архитектура backbone, FPN и FCOS
  data.py        Dataset GWHD и обработка рамок
  transforms.py  Подготовка изображения в тензор
  engine.py      Assignment, losses, обучение эпохи и метрики
  inference.py   Декодирование и NMS
  api.py         FastAPI: /health и /predict
scripts/
  download_data.py    Загрузка и безопасная распаковка GWHD
  inspect_data.py     Проверка split-ов и разметки
  train.py            Обучение и сохранение checkpoints
  evaluate.py         Оценка checkpoint и визуальные примеры
  sweep_thresholds.py Перебор порогов confidence
reports/
  Пояснение_кода.md   Подробный разбор кода и план защиты
  REPORT_TEMPLATE.md  Шаблон отчёта
```

## Данные

Используется [Global Wheat Head Dataset 2021](https://zenodo.org/records/5092309). Docker Compose по умолчанию загружает JPEG-архив этого датасета с [Zenodo](https://zenodo.org/records/8062267); его MD5 проверяется перед распаковкой. Можно выбрать исходный PNG-архив через переменную `DATASET_VARIANT=official_png`.

Данные и аннотации хранятся в `data/`, которая исключена из Git. Загрузка:

```bash
docker compose run --rm download
```

Проверить структуру и статистику split-ов:

```bash
docker compose run --rm --entrypoint python train \
  scripts/inspect_data.py --data-dir /app/data/raw
```

Обучение использует train, выбор модели и порога — validation, итоговая оценка — test. Эти split-ы не объединяются.

## Требования

Для запуска и инференса достаточно Docker Engine и Docker Compose. Python и библиотеки проекта на хост устанавливать не нужно.

По умолчанию используется CPU-сборка PyTorch. Обучение на CPU медленное: в проведённом эксперименте с ResNet-18 восемь эпох заняли около 6 часов 21 минуты на использованной машине. Время зависит от CPU, числа workers, размера изображения и дисковой скорости.

Для GPU нужны NVIDIA GPU, совместимый драйвер NVIDIA и NVIDIA Container Toolkit. Compose override использует CUDA 12.1 сборку PyTorch:

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm train --amp
```

## Обучение

Запустить MLflow локально и обучить собственную baseline-модель:

```bash
docker compose up -d mlflow
docker compose run --rm train \
  --epochs 8 --image-size 512 --batch-size 2 --workers 2 \
  --backbone tiny
```

Отдельный запуск с ImageNet-предобученным ResNet-18:

```bash
docker compose run --rm train \
  --epochs 8 --image-size 512 --batch-size 2 --workers 2 \
  --backbone resnet18 --pretrained-backbone \
  --output-dir /app/artifacts/experiment_resnet18
```

Первый запуск ResNet-18 скачивает начальные веса ImageNet. Checkpoint-ы и результаты сохраняются в `artifacts/`, подключённом как том; удаление контейнера их не удаляет.

Параметр `--epochs` задаёт конечное общее число эпох. Чтобы продолжить обучение из сохранённого состояния, передайте checkpoint через `--resume-from` и укажите больший итоговый номер эпохи:

```bash
docker compose run --rm train \
  --epochs 12 --resume-from /app/artifacts/experiment_resnet18/last/model.pt \
  --output-dir /app/artifacts/experiment_resnet18
```

`best/model.pt` — checkpoint с лучшей validation mAP@0.5. `last/model.pt` — последнее состояние, включая optimizer и scheduler, для продолжения обучения.

## Оценка и выбор порога

Оценить сохранённый checkpoint:

```bash
docker compose run --rm --entrypoint python train \
  scripts/evaluate.py --data-dir /app/data/raw --split test \
  --checkpoint /app/artifacts/experiment_resnet18/best/model.pt
```

Подобрать confidence threshold следует на validation, а выбранный порог один раз зафиксировать для test. Например, для воспроизведения проведённого эксперимента:

```bash
docker compose run --rm --no-deps --entrypoint python train \
  scripts/sweep_thresholds.py --data-dir /app/data/raw \
  --checkpoint /app/artifacts/experiment_resnet18/best/model.pt \
  --split val --thresholds 0.05 0.1 0.15 0.2 0.3 0.4 0.5
```

Метрики и sweep JSON сохраняются рядом с checkpoint; изображения с предсказаниями записываются в папку `examples_<split>`.

## Результаты экспериментов

### Сравнение на test

Для каждой модели confidence threshold выбран по её validation sweep и затем зафиксирован для test. Baseline оценивался с threshold `0.3`, ResNet-18 — с threshold `0.15`.

| Модель | Лучший epoch | Test threshold | mAP@0.5 | Precision | Recall | Count MAE |
|---|---:|---:|---:|---:|---:|---:|
| FCOS с собственным tiny backbone | 7 | 0.30 | 0.0602 | 0.1899 | 0.1168 | **20.33** |
| FCOS с ResNet-18 ImageNet backbone | 2 | 0.15 | **0.1962** | **0.4966** | **0.2573** | 23.93 |

ResNet-18 повысил mAP@0.5, precision и recall на test, но средняя ошибка подсчёта стала немного выше. Следовательно, нельзя утверждать, что transfer learning улучшил все показатели.

Для ResNet-18 на validation при threshold `0.15` получены mAP@0.5 `0.6243`, precision `0.8383`, recall `0.6568`, count MAE `7.62`. На test качество оказалось заметно ниже: mAP@0.5 `0.1962`, recall `0.2573`, count MAE `23.93`. Разрыв может быть связан с переобучением и/или различием распределений изображений. Порог выбирался по validation, не по test.

Метрики рассчитаны собственным evaluator проекта. mAP@0.5 использует IoU порог 0.5; count MAE сравнивает только количество предсказанных и истинных рамок на изображение и не оценивает точность координат.

### MLflow

Локальный MLflow доступен на [http://localhost:5000](http://localhost:5000). Он хранит параметры запуска, метрики, кривые обучения и артефакты. Состояние сервера находится в `mlruns/`; оно исключено из Git.

## Запуск API с готовым checkpoint

Compose по умолчанию использует `artifacts/best/model.pt`. Убедитесь, что файл существует, затем запустите сервис:

```bash
docker compose up --build -d api
curl http://localhost:8000/health
```

API принимает PNG/JPEG/WEBP до 20 MiB. Swagger UI доступен по адресу [http://localhost:8000/docs](http://localhost:8000/docs).

JSON запрос с координатами рамок:

```bash
curl -X POST 'http://localhost:8000/predict?score_threshold=0.15' \
  -F 'file=@path/to/image.jpg'
```

Чтобы получить само изображение с зелёными рамками и confidence-оценками, вызовите `POST /predict/visualize`:

```bash
curl -X POST 'http://localhost:8000/predict/visualize?score_threshold=0.15' \
  -F 'file=@path/to/image.jpg' --output prediction.jpg
xdg-open prediction.jpg
```

Оба endpoint принимают одинаковые параметры `score_threshold` и `max_detections`. `/predict` возвращает JSON с исходным размером, рамками `bbox_xyxy` и MLflow run ID; `/predict/visualize` — JPEG с отрисованными детекциями. API не запускает обучение.

Чтобы использовать ResNet-18 checkpoint, укажите в `docker-compose.yml` для сервиса `api` переменную `CHECKPOINT` со значением `/app/artifacts/experiment_resnet18/best/model.pt`, затем пересоздайте контейнер:

```bash
docker compose up --build -d --force-recreate api
```

## Конфигурация Docker и хранение файлов

- `Dockerfile` устанавливает Python, PyTorch/torchvision и зависимости проекта.
- `docker-compose.yml` описывает MLflow, скачивание данных, обучение и API.
- `docker-compose.gpu.yml` добавляет CUDA вариант и GPU runtime.
- `data/`, `artifacts/`, `mlruns/` подключаются как каталоги хоста и исключены из Git.
- Версии Python-библиотек закреплены в `requirements.txt`; версии PyTorch/torchvision задаются в Dockerfile.

## Основные метрики

- **IoU** — отношение площади пересечения двух рамок к площади их объединения.
- **Precision** — доля верных детекций среди всех предсказаний.
- **Recall** — доля найденных объектов среди всех размеченных.
- **mAP@0.5** — площадь под precision-recall кривой при сопоставлении рамок с IoU не ниже 0.5.
- **Count MAE** — средняя абсолютная ошибка числа найденных рамок на изображение.

## Источники

- Tian et al., [FCOS: Fully Convolutional One-Stage Object Detection](https://arxiv.org/abs/1904.01355), ICCV 2019.
- David et al., [Global Wheat Head Dataset 2021](https://zenodo.org/records/5092309).
- [Global Wheat Head Detection 2021: An Improved Dataset](https://doi.org/10.34133/2021/9846158).
