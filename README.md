# Прогнозирование стоимости аренды жилья

В проекте используются данные Inside Airbnb о расположении жилья, его характеристиках и условиях аренды.

**Цель проекта** — разработать воспроизводимый ML-пайплайн для прогнозирования стоимости аренды жилья по данным объявлений.

## Запуск обучения

В окружении Python 3.11 установите зависимости командой `python -m pip install -r requirements.txt`. Укажите `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY` в локальном файле `.env` в корне проекта.

Запустите `python -m jupyterlab 01_training.ipynb` и выполните все ячейки по порядку. Ноутбук читает `s3://mlops26-course-bucket/prepared/listings.csv` напрямую из Yandex Object Storage.

Для обучения и проверки единого Pipeline выполните все ячейки `02_pipeline.ipynb`. Обученная модель вместе с предобработкой сохранится локально в `model.pkl`.

## Структура проекта

- `01_read_data.ipynb`, `01_training.ipynb`, `02_pipeline.ipynb` — чтение данных, сравнение моделей и проверка Pipeline.
- `train.py` и `Dockerfile.train` — обучение случайного леса.
- `app.py` и `Dockerfile.api` — прогноз через FastAPI.
- `compose.yaml` — запуск сервисов и общий том модели.

## Запуск в Docker

Запустите Docker Desktop. Из корня проекта с настроенным `.env` выполните команду

```powershell
docker compose up --build
```

Сервис `train` сохраняет Pipeline в томе `models` по пути `/models/model.pkl`. После успешного обучения запускается `api`. Откройте [Swagger UI](http://localhost:8000/docs) или отправьте запрос из второго окна PowerShell.

```powershell
$body = '{"latitude":51.5111,"longitude":-0.19825,"accommodates":2,"bathrooms":1,"bedrooms":1,"beds":1,"minimum_nights":4,"neighbourhood_cleansed":"Kensington and Chelsea","property_type":"Entire rental unit","room_type":"Entire home/apt"}'
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType 'application/json' -Body $body
```

Поле `price` содержит прогноз стоимости аренды. Для запуска только обучения используйте `docker compose run --build --rm train`.

## MLflow

Выполните `03_mlflow.ipynb` в том же окружении. В корне проекта запустите интерфейс для сравнения моделей.

```powershell
mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Откройте [MLflow](http://127.0.0.1:5000) и выберите эксперимент `Inside Airbnb`. Основная метрика — `test_mae`.

## Тесты

Из корня проекта выполните `python -m pytest -v`. Тесты используют искусственные данные и не требуют доступа к S3, Docker или сохранённой модели.

## Streamlit

Для первого запуска выполните `01_read_data.ipynb` и `02_pipeline.ipynb`. Приложение использует локальные `data/listings.csv` и `model.pkl` для расчёта эталонных прогнозов на тестовой выборке.

```powershell
python -m streamlit run streamlit_app.py
```

Загрузите CSV с десятью признаками из примера запроса к API или с готовыми положительными прогнозами в столбце `prediction`. Если этот столбец есть, приложение использует его без пересчёта.

## Статистическое сравнение моделей

Выполните `04_statistics.ipynb` с доступом к S3. Парный групповой bootstrap по объявлениям (10 000 повторов) показал снижение тестовой MAE у случайного леса на 17,87 единицы цены (14,88%) относительно линейной регрессии. 95% доверительный интервал разницы — [10,91; 24,21]. Распределения сохраняются локально в `bootstrap_results.csv`.
