FROM python:3.12-slim AS api
WORKDIR /app
ENV PYTHONPATH=/app/src PYTHONDONTWRITEBYTECODE=1
RUN pip install --no-cache-dir fastapi==0.168.1 uvicorn==0.57.0 pydantic==2.14.4

FROM api AS web
RUN pip install --no-cache-dir httpx==0.29.0
COPY src/vehicle_insurance_prediction_service/ /app/src/vehicle_insurance_prediction_service/
ENV INFERENCE_URL=http://inference:8000
EXPOSE 8007
CMD ["uvicorn", "vehicle_insurance_prediction_service.app:app", "--host", "0.0.0.0", "--port", "8007"]

FROM api AS inference
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir catboost==1.2.10 pandas==3.0.6 numpy==2.5.3 scikit-learn==1.10.0 joblib==1.6.0
COPY src/vehicle_insurance_prediction_service/ /app/src/vehicle_insurance_prediction_service/
EXPOSE 8000
CMD ["uvicorn", "vehicle_insurance_prediction_service.inference:app", "--host", "0.0.0.0", "--port", "8000"]

FROM api AS xgboost
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir mlflow-skinny==3.18.1 skops==0.16.0 xgboost-cpu==3.4.1 \
    pandas==3.1.2 numpy==2.5.5 scipy==1.18.1 scikit-learn==1.10.0
COPY src/vehicle_insurance_prediction_service/ /app/src/vehicle_insurance_prediction_service/
EXPOSE 8000
CMD ["uvicorn", "vehicle_insurance_prediction_service.inference:app", "--host", "0.0.0.0", "--port", "8000"]

# Preserve the single-process runtime for plain docker build.
FROM inference AS local
EXPOSE 8007
CMD ["uvicorn", "vehicle_insurance_prediction_service.app:app", "--host", "0.0.0.0", "--port", "8007"]
