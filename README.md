# Прогнозирование стоимости аренды жилья

В проекте используются данные Inside Airbnb о расположении жилья, его характеристиках и условиях аренды.

**Цель проекта** — разработать воспроизводимый ML-пайплайн для прогнозирования стоимости аренды жилья по данным объявлений.

## Запуск обучения

В окружении Python 3.11 установите зависимости командой `python -m pip install -r requirements.txt`. Укажите `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY` в локальном файле `.env` в корне проекта.

Запустите `python -m jupyterlab 01_training.ipynb` и выполните все ячейки по порядку. Ноутбук читает `s3://mlops26-course-bucket/prepared/listings.csv` напрямую из Yandex Object Storage.

Для обучения и проверки единого Pipeline выполните все ячейки `02_pipeline.ipynb`. Обученная модель вместе с предобработкой сохранится локально в `model.pkl`.

## Обучение в Docker

Запустите Docker Desktop и выполните из корня проекта с настроенным `.env` следующие команды.

```powershell
docker compose build train
docker compose run --rm train
```

После завершения контейнера модель останется в именованном томе `models` по пути `/models/model.pkl`.
