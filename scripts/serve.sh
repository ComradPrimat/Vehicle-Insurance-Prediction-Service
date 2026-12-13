#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
exec .venv/bin/uvicorn vehicle_insurance_prediction_service.app:app --host 0.0.0.0 --port "${PORT:-8007}"
