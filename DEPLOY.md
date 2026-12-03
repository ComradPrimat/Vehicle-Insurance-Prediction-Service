# Деплой Vehicle-Insurance-Prediction-Service

Развёрнуто на VM из Terraform (`~/.config/terraform/zvirt-ansible-nodes`):
`ansible-node04` = 10.248.16.58 (Ubuntu 24.04, 2 vCPU / 4 GiB).

## Что запущено
- Docker Engine 29.10.1 + Compose v2.40.3 (apt, `docker.io`/`docker-compose-v2`).
- Каталог приложения на VM: `/home/ansible/vip` (ветка `origin/sabkvq`, коммит db3133b).
- `docker compose up -d`, контейнер `vehicle-insurance-web-1`, образ `vehicle-insurance-web`.
- Порт: `0.0.0.0:8007` → 8007, `restart: unless-stopped`, healthcheck на `/api/health`.
- Модель монтируется read-only из `./artifacts` (`MODEL_PATH=/app/artifacts/model.cbm`).

## Адреса
- Форма: http://10.248.16.58:8007/
- Swagger UI: http://10.248.16.58:8007/docs (тёмная тема, кнопка «Try it out» работает)
- ReDoc: http://10.248.16.58:8007/redoc
- OpenAPI JSON: http://10.248.16.58:8007/openapi.json
- Health: http://10.248.16.58:8007/api/health → `{"status":"ready"}`
- Метрики модели: http://10.248.16.58:8007/api/model

## Проверки
- `GET /` → 200, форма отдаётся.
- `POST /api/predict` с примером из контракта → 200, `probability=0.4926`, `Response=0`.
- Неверный ввод (`Gender: "X"`) → 422 с Pydantic-деталями.
- `compose ps` → `Up (healthy)`, `curl /api/health` → `ready`.
- Локально `pytest -q` → 3 passed.

## Модель (реальные данные)
Данные: `train.csv` с Yandex Disk (11 504 798 строк, 662 MB, md5 проверен).
Последний 1 000 000 строк — holdout, остальные 10 504 798 — пул обучения,
из него случайная 10% выборка = 1 049 793 строки (seed 42).
CatBoost: 1000 итераций, depth 6, lr 0.07, early stopping на 20% validation.

Holdout (последний 1M, positive rate 12.27%):
- ROC AUC **0.8773**
- Average precision **0.4352**
- Log loss **0.2531**, Brier 0.0827
- At threshold 0.5: precision 0.584, recall 0.085, F1 0.149
- Best F1 0.485 при пороге 0.25

Топ-признаки: Previously_Insured 49.6%, Vehicle_Damage 12.5%, Vintage 11.1%, Age 10.8%.

Скрипты: `scripts/split_dataset.py`, `scripts/evaluate_holdout.py`,
`artifacts/holdout_metrics.json`. Для переобучения на полной выборке:

```bash
uv run python -m vehicle_insurance_prediction_service.train \
  --train data/raw/train_sample.csv --output artifacts --sample-fraction 1.0 --iterations 1000
```

затем `docker compose restart web`. Каталог `artifacts` примонтирован, пересборка образа не нужна.

## API-документация
OpenAPI 3.1 генерируется FastAPI: заголовок, описание, теги `inference` / `service`,
описания каждого поля `Customer`, примеры запроса и ответа, модели ошибок 422/503.
`model_version` в ответе читается из `artifacts/metrics.json` (сейчас `v1.0.0`).

## Управление
```bash
ssh ansible@10.248.16.58
cd ~/vip
sudo docker compose ps
sudo docker compose logs -f web
sudo docker compose restart web
sudo docker compose down
```
