# Проверки v0.1.0 · 2026-11-23

- Автоматические тесты: 3 passed (API contract, inference parity, train/refit/submission).
- Playwright/Brave: реальная отправка формы, совпадение UI с JSON, изменение значений, ширина 390px без overflow, JavaScript errors = 0.
- Доступность проверена локально на порту 8007; доступ с другого компьютера отдельно не подтверждён.
- Исходные CSV перенесены без изменения содержимого в data/raw.
- Dockerfile не собирался; публичный деплой не выполнялся.
- Есть нефатальное deprecation warning Starlette TestClient/httpx; тесты проходят.

## Метрики holdout (не Kaggle leaderboard)

```json
{
  "validation_roc_auc": 0.8727105618132511,
  "validation_average_precision": 0.4180866776264317,
  "validation_log_loss": 0.25653670350772906,
  "train_rows": 275696,
  "validation_rows": 68924,
  "source_rows": 11504798,
  "sampled_rows": 344620,
  "sample_fraction": 0.03,
  "model_version": "v0.1.0",
  "task_type": "CPU",
  "seed": 42,
  "best_iterations": 598,
  "source": "train.csv"
}
```
