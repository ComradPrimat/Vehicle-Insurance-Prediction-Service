"""Vehicle Insurance Prediction Service."""
__version__ = "0.1.0"
def main():
    import uvicorn
    uvicorn.run("vehicle_insurance_prediction_service.app:app",host="0.0.0.0",port=8007)
