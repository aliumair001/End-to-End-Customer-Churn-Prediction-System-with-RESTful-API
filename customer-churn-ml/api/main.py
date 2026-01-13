"""
FastAPI application for Customer Churn Prediction.
Provides REST API endpoints for health check and churn prediction.
"""

import os
import sys
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.schema import CustomerData, ChurnPrediction, HealthResponse
from api.model_loader import model_loader


# Lifespan context manager for startup/shutdown events
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager to handle startup and shutdown events.
    Loads the model at startup.
    """
    # Startup: Load the model
    print("\n" + "=" * 60)
    print("  Starting Customer Churn Prediction API")
    print("=" * 60)
    
    model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'churn_model.pkl')
    
    if not model_loader.load_model(model_path):
        print("⚠️  WARNING: Model not loaded. Prediction endpoint will not work.")
    
    print("=" * 60)
    print("  API is ready to accept requests")
    print("=" * 60 + "\n")
    
    yield
    
    # Shutdown: Cleanup (if needed)
    print("\n" + "=" * 60)
    print("  Shutting down API")
    print("=" * 60 + "\n")


# Initialize FastAPI app
app = FastAPI(
    title="Customer Churn Prediction API",
    description="Production-ready API for predicting customer churn using Machine Learning",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["Root"])
async def root():

    return {
        "message": "Customer Churn Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "docs": "/docs"
        }
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """
    Health check endpoint.
    Returns the status of the API and whether the model is loaded.
    """
    return HealthResponse(
        status="healthy",
        model_loaded=model_loader.is_loaded(),
        model_name=model_loader.get_model_name()
    )


@app.post("/predict", response_model=ChurnPrediction, tags=["Prediction"])
async def predict_churn(customer: CustomerData):
    """
    Predict customer churn based on input features.
    
    Args:
        customer: Customer data following the CustomerData schema
        
    Returns:
        ChurnPrediction object with prediction and probability
        
    Raises:
        HTTPException: If model is not loaded or prediction fails
    """
    try:
        # Check if model is loaded
        if not model_loader.is_loaded():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model not loaded. Please contact the administrator."
            )
        
        # Get model and preprocessor
        model = model_loader.get_model()
        preprocessor = model_loader.get_preprocessor()
        
        # Convert input to DataFrame
        input_data = pd.DataFrame([customer.dict()])
        
        # Preprocess the input
        try:
            processed_data = preprocessor.transform_new_data(input_data)
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Error preprocessing input data: {str(e)}"
            )
        
        # Make prediction
        try:
            prediction = model.predict(processed_data)[0]
            probability = model.predict_proba(processed_data)[0][1]
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Error making prediction: {str(e)}"
            )
        
        # Determine confidence level
        if probability >= 0.7 or probability <= 0.3:
            confidence = "High"
        elif probability >= 0.55 or probability <= 0.45:
            confidence = "Medium"
        else:
            confidence = "Low"
        
        # Format response
        churn_status = "Yes" if prediction == 1 else "No"
        
        return ChurnPrediction(
            churn_prediction=churn_status,
            churn_probability=round(probability, 4),
            confidence=confidence
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Unexpected error: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    
    # Run the API
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
