# Как запустить сервис прогноза

В Docker Compose работают два процесса FastAPI в разных контейнерах.

```text
Браузер → web:8007 → inference:8000 → /app/artifacts/model.cbm
```

**web** раздаёт форму, проверяет поля запроса и отправляет их во внутренний сервис.
**inference** выполняет предобработку и прогноз. Только у него есть доступ к каталогу
с моделью, который монтируется в режиме чтения. Порт 8000 доступен внутри сети Compose.
Чтобы запустить проект локально без доступа с других компьютеров, укажите BIND_ADDRESS.

## Docker Compose

В корне проекта нужны `artifacts/model.cbm` и соответствующий ему `artifacts/metrics.json`.
Исходные CSV в контейнеры не копируются.

```bash
BIND_ADDRESS=127.0.0.1 docker compose up -d --build
docker compose ps
curl -fsS http://127.0.0.1:8007/api/health
curl -fsS http://127.0.0.1:8007/api/model
```

Веб-сервис стартует после успешной проверки готовности модели.
[Swagger UI](http://127.0.0.1:8007/docs) показывает схему запроса и пример профиля.
Чтобы получить прогноз, отправьте запрос на тот же порт.

```bash
curl -fsS http://127.0.0.1:8007/api/predict \
  -H 'Content-Type: application/json' \
  -d '{"Gender":"Male","Age":44,"Driving_License":1,"Region_Code":28,"Previously_Insured":0,"Vehicle_Age":"1-2 Year","Vehicle_Damage":"Yes","Annual_Premium":40454,"Policy_Sales_Channel":26,"Vintage":217}'
```

В ответе `probability` обозначает вероятность отклика клиента. Поле `Response` равно 1,
когда вероятность достигает порога `threshold` (0,5). Поле `model_version` берётся из
метаданных при загрузке модели.

* При отсутствии модели прямой запрос в inference на `/api/health` вернёт `model_missing`.
* При недоступности inference или ошибке прогноза веб-сервис вернёт HTTP 503.
* Неверный профиль клиента даёт HTTP 422 ещё до обращения в inference.

После замены пары файлов модели и метрик выполните `docker compose restart inference`.
При изменении кода предобработки пересоберите контейнеры. Для диагностики используйте
`docker compose logs inference web`. Остановка выполняется командой `docker compose down`.

## Без Docker

Из корня проекта с установленными зависимостями и активным виртуальным окружением
запустите команды в отдельных терминалах.

```bash
PYTHONPATH=src python -m uvicorn vehicle_insurance_prediction_service.inference:app --host 127.0.0.1 --port 8000
```

```bash
PYTHONPATH=src INFERENCE_URL=http://127.0.0.1:8000 python -m uvicorn vehicle_insurance_prediction_service.app:app --host 127.0.0.1 --port 8007
```

Если не задать `INFERENCE_URL`, приложение web загрузит модель самостоятельно.
Переменная `MODEL_PATH` позволяет выбрать другой файл модели. Метрики читаются из
`metrics.json` рядом с указанным файлом.

## Разбор одного профиля

POST /api/explain принимает тот же JSON, что POST /api/predict. Возвращает probability и до трёх факторов, отсортированных по абсолютному вкладу. В effect хранится знаковый вклад SHAP в логарифм отношения шансов. Вклады производных полей суммируются с исходными. Совместный признак повреждений и страховки входит в одну группу с обоими полями. Вероятность альтернативного сценария рассчитывается отдельным запросом к /api/predict.
