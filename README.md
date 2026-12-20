# Inside Airbnb — прогноз стоимости аренды жилья

Предварительная задача регрессии — предсказать price по характеристикам жилья, расположению и условиям аренды. На первом этапе проверяем загрузку и структуру данных.

## Источник и доступ

Inside Airbnb, Yandex Object Storage, регион ru-central1, endpoint https://storage.yandexcloud.net, объект s3://mlops26-course-bucket/prepared/listings.csv.

В корне проекта создайте локальный файл .env с двумя строками вида ИМЯ=значение. AWS_ACCESS_KEY_ID содержит идентификатор ключа, AWS_SECRET_ACCESS_KEY — секретный ключ. Можно задать их в окружении процесса, оно имеет приоритет. Не включайте ключи и данные в Git.

## Запуск в Windows

Из корня репозитория в Anaconda PowerShell Prompt выполните

~~~powershell
conda create -n mlops26 python=3.11 -y
conda activate mlops26
python -m pip install -r requirements.txt
python -m ipykernel install --user --name mlops26 --display-name "Python (mlops26)"
python -m jupyterlab 01_read_data.ipynb
~~~

Выберите ядро Python (mlops26). Для локального окружения uv в PowerShell используйте

~~~powershell
uv venv --python 3.11
uv pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab 01_read_data.ipynb
~~~

Если .venv уже подготовлена, достаточно последней команды. В JupyterLab используйте ядро Python 3 этого окружения и Run All.

## Файлы и проверки

- 01_read_data.ipynb читает CSV напрямую через boto3, показывает первые строки, типы и пропуски. Первый запуск требует доступного S3.
- data/listings.csv создаётся из загруженной таблицы, если файла ещё нет. При обновлении источника существующая копия может устареть.
- read_data сначала обращается к S3. Проверка с суффиксом .missing должна вывести сообщение о переходе к локальному файлу. Без резервного пути ошибка доступа передаётся вызывающему коду. Ошибки разбора CSV не скрываются.
- requirements.txt фиксирует версии основных библиотек. .gitignore исключает локальные файлы, окружения и секреты.

## Первичная проверка выборки

20 151 строка, 13 столбцов, 8 986 уникальных listing_id, три даты snapshot_date. Есть 960 полных повторов сверх первых вхождений. При дальнейшем разделении выборки следует учитывать повторные наблюдения одного объявления, чтобы избежать утечки между обучением и тестом.

В price нет пропусков. Медиана 174, диапазон от 4,32 до 23 686. Валюта в таблице не указана. Пропуски есть в bedrooms (1 548), beds (682), minimum_nights (40) и bathrooms (31). Данные на этом этапе не очищались.
