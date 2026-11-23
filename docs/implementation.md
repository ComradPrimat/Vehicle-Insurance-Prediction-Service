# Vehicle Insurance Prediction Service · v0.1.0

Первая версия решения Kaggle [Playground S4E7](https://www.kaggle.com/competitions/playground-series-s4e7).
**Response = 1 — клиент заинтересовался предложением автострахования. Это не оценка права на страхование и не решение об одобрении.**

## Открыть веб-интерфейс
Веб-интерфейс: http://localhost:8007/
Swagger и примеры JSON: http://localhost:8007/docs
Метрики текущей модели: http://localhost:8007/api/model

Ввести свои 10 значений и нажать «Рассчитать Response». Форма отправляет JSON в **POST /api/predict**, показывает вероятность отклика и класс при пороге 0.5. Порог технический; для маркетингового использования его стоит выбирать по стоимости контакта и выгоде, а не считать бизнес-оптимальным.

## Структура
```
src/vehicle_insurance_prediction_service/
  features.py       # единая предобработка обучения и API
  train.py          # выборка, validation, refit, submission
  app.py            # FastAPI, Pydantic, health и метрики
  web/index.html    # адаптивная форма без сборщика; fetch к API
tests/              # валидация, inference parity, обучение и submission
notebooks/solution.ipynb
artifacts/          # локальная модель, метрики, важности признаков
data/raw/           # исходные CSV, не включаются в Git
docs/specification-original.md  # исходная спецификация сохранена
```

## Установка и запуск
```bash
cd Vehicle-Insurance-Prediction-Service
uv sync --extra dev
uv run uvicorn vehicle_insurance_prediction_service.app:app --host 0.0.0.0 --port 8007
```
Для установки только runtime без дополнительного DS-стека:
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python --no-deps -e .
.venv/bin/uvicorn vehicle_insurance_prediction_service.app:app --host 0.0.0.0 --port 8007
```
API доступен в локальной сети, без аутентификации; публичный деплой в этой версии не настраивался.

## Обучение
CSV уже расположены в `data/raw/`. Данные и модель не коммитятся.
```bash
# v1: воспроизводимая случайная ~3% выборка из ВСЕГО train, не первые строки
.venv/bin/python -m vehicle_insurance_prediction_service.train --sample-fraction 0.03 --iterations 600
# Полное обучение (значительно дольше, больше RAM); заодно submission на всём test
.venv/bin/python -m vehicle_insurance_prediction_service.train --sample-fraction 1 --iterations 1500 --predict-test
# GPU при доступной NVIDIA/CUDA: добавить --task-type GPU
```
Чтение чанками по 250000; отбор Bernoulli RNG seed=42. На выбранных строках stratified 80/20. CatBoost без `id`, с нативными категориальными признаками, early stopping на validation, ROC AUC / AP / log loss. Финальная модель переобучается на всей выбранной выборке с числом деревьев, выбранным на validation. Метрики в `artifacts/metrics.json` относятся к holdout до refit, не к скрытому Kaggle test. Ограничение выборки и исходное число строк записаны в метриках. Без `--predict-test` submission не строится; с флагом test обрабатывается чанками в исходном порядке, записывается `id,Response` с **вероятностями**.
После обучения перезапустить API (модель загружается при старте). Альтернативный путь модели: переменная `MODEL_PATH`.

## Контракт
```bash
curl http://localhost:8007/api/predict -H 'Content-Type: application/json' -d '{"Gender":"Male","Age":44,"Driving_License":1,"Region_Code":28,"Previously_Insured":0,"Vehicle_Age":"1-2 Year","Vehicle_Damage":"Yes","Annual_Premium":40454,"Policy_Sales_Channel":26,"Vintage":217}'
```
Ответ: `{"probability": 0.32, "Response": 0, "threshold": 0.5, "model_version": "v0.1.0"}` (число только иллюстрация).
`Region_Code`, `Policy_Sales_Channel` — исходные коды из CSV; `Vintage` — дни отношений с клиентом; `Annual_Premium` — исходные единицы датасета. Не передавайте id и Response на вход. HTTP 422 — неверные поля/диапазон/категория, HTTP 503 — модель отсутствует. GET `/api/health`: `ready` или `model_missing`.

## Проверки
```bash
.venv/bin/python -m pytest -q
```
Проверяются обязательные/лишние поля, числовые диапазоны, неверные категории, отсутствие модели, совпадение API с прямым CatBoost predict_proba, полный цикл training/refit, схема submission и сохранение id. Синтетические fixtures временные, в рабочую модель не попадают.
Ручной smoke: открыть форму, изменить значения, нажать кнопку; в Network виден POST /api/predict, результат совпадает с JSON API. `notebooks/solution.ipynb` содержит EDA на ограниченном объёме данных и запуск того же training-модуля.

## Docker Compose
Основной контейнерный запуск описан в корневом `compose.yaml`.
Из корня проекта (Docker Engine и Compose plugin должны быть установлены):
```bash
docker compose config -q
docker compose up -d --build
docker compose ps
docker compose logs -f web
```
Форма: http://localhost:8007/ ; Swagger: http://localhost:8007/docs .
Модель и метрики монтируются из `./artifacts` только для чтения; в образ не включаются. Перед запуском нужны каталог `artifacts` и обученный `model.cbm`. При отсутствии каталога Compose завершится с ошибкой; без модели API вернёт 503, healthcheck будет unhealthy.

Если порт 8007 занят ранее запущенным Python-сервисом, можно запустить контейнер параллельно:
```bash
PORT=8008 docker compose up -d --build
```
Тогда форма доступна на http://localhost:8008/ . `BIND_ADDRESS=127.0.0.1` ограничивает доступ своим компьютером (по умолчанию 0.0.0.0). После замены модели: `docker compose restart web`. Остановка контейнеров: `docker compose down`; локальные artifacts не удаляются.

Для контейнерного запуска необходимы Docker Engine и Compose plugin. Сборка и контейнерный запуск пока не проверены. Проверка YAML и параметров выполнена отдельно; это не заменяет `docker compose config` и проверку образа.

## Текущее состояние v1

Модель обучена: ROC AUC **0.87271**, AP **0.41809**, log loss **0.25654**. Случайная выборка 344620 строк, holdout 68924 строки. Для запуска сервиса используйте команды выше. Проверки и ограничения: `docs/validation.md`.

Повторить браузерную проверку: `.venv/bin/python scripts/check_web.py` (нужен Brave; другой бинарник задаётся `BROWSER_PATH`). Скриншоты сохраняются в `runtime/`.

Ручной запуск: `./scripts/serve.sh`. Логи текущего процесса: `runtime/server.log`, PID: `runtime/server.pid`. Для остановки именно этого сервера сначала проверьте PID и команду процесса, затем отправьте SIGTERM. Для нового клона перед Compose/веб-запуском сначала обучите модель или скопируйте доверенный `artifacts/model.cbm`.
