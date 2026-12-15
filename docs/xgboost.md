# Запуск XGBoost из MLflow

Сервис поддерживает сохранённый через mlflow.sklearn пайплайн с ColumnTransformer, OneHotEncoder и XGBClassifier в формате skops. Десять исходных полей преобразуются внутри пайплайна. Веса остаются за пределами Git. При старте сервис сверяет оценку с суммой SHAP на логарифмической шкале. Для бинарной классификации используется порог 0,5.

## Загрузка по Run ID на сервере с доступом к MLflow

В корне проекта на Linux x86-64 с Docker Compose v2 создайте локальный файл .env. Укажите адрес MLflow, доступный из контейнера, и только один селектор. Можно использовать MLFLOW_MODEL_URI=models:/m-… вместо MLFLOW_RUN_ID. Если запуск содержит несколько моделей, нужен точный URI.

```dotenv
MLFLOW_TRACKING_URI=http://MLFLOW_HOST:5050
MLFLOW_RUN_ID=RUN_ID
BIND_ADDRESS=127.0.0.1
PORT=18027
```

```bash
mkdir -p artifacts
docker compose -f compose.yaml -f compose.xgboost.yaml up -d --build --wait --wait-timeout 300
curl -fsS http://127.0.0.1:18027/api/model
curl -fsS http://127.0.0.1:18027/api/health
```

В ответе ожидаются model_type XGBoost и model_version с ID выбранной модели. Если загрузка не удалась, проверьте логи inference. Для смены модели обновите селектор и повторите up. При каждом старте inference нужна доступность MLflow.

## Автономный запуск

Скопируйте каталог доверенной модели с MLmodel и model.skops в artifacts/egor. Уберите MLFLOW_MODEL_URI и MLFLOW_RUN_ID, задайте MLFLOW_MODEL_DIR=/app/artifacts/egor. Используйте те же команды. Если в каталоге есть оба файла, доступ к MLflow не потребуется. Не помещайте в Git модель, конфиги сетей и секреты.

## Портрет и прогноз Llama

Для подтверждённого аккаунта Workers Free добавьте в .env переменные CLOUDFLARE_ACCOUNT_ID, CLOUDFLARE_WORKERS_FREE_CONFIRMED=1 и FLUX_TOKEN_FILE с абсолютным путём к файлу вне проекта. В файле должна быть только строка токена Workers AI без Bearer, права 600. Compose монтирует секрет в web и portrait. Не публикуйте порт для внешнего доступа без ограничения запросов к /api/vibe и /api/poster на прокси.

```bash
docker compose -f compose.yaml -f compose.xgboost.yaml -f compose.ai.yaml up -d --build --wait --wait-timeout 300
curl -fsS http://127.0.0.1:18027/api/poster/providers
```

Проверьте прогноз, объяснение и обе кнопки на тестовой анкете перед переключением прокси. Для отката оставьте предыдущий deployment на старом порту и используйте отдельное имя проекта через COMPOSE_PROJECT_NAME. Без compose.xgboost.yaml сохраняется режим CatBoost.

[Описание запроса Llama](vibe.md) · [Генерация портрета](posters.md)
