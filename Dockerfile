FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && apt-get clean
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ src/
ENV PYTHONPATH=/app/src
EXPOSE 8007
CMD ["uvicorn", "vehicle_insurance_prediction_service.app:app", "--host", "0.0.0.0", "--port", "8007"]
