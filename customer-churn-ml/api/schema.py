
from pydantic import BaseModel, Field, ConfigDict
from typing import Optional

class CustomerData(BaseModel):
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "gender": "Female",
                "SeniorCitizen": "No",
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 12,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 70.35,
                "TotalCharges": 844.20
            }
        }
    )
    
    gender: str = Field(..., description="Customer gender (Male/Female)")
    SeniorCitizen: str = Field(..., description="Whether customer is senior citizen (Yes/No)")
    Partner: str = Field(..., description="Whether customer has a partner (Yes/No)")
    Dependents: str = Field(..., description="Whether customer has dependents (Yes/No)")
    tenure: int = Field(..., ge=0, description="Number of months customer has stayed")
    PhoneService: str = Field(..., description="Whether customer has phone service (Yes/No)")
    MultipleLines: str = Field(..., description="Whether customer has multiple lines")
    InternetService: str = Field(..., description="Type of internet service")
    OnlineSecurity: str = Field(..., description="Whether customer has online security")
    OnlineBackup: str = Field(..., description="Whether customer has online backup")
    DeviceProtection: str = Field(..., description="Whether customer has device protection")
    TechSupport: str = Field(..., description="Whether customer has tech support")
    StreamingTV: str = Field(..., description="Whether customer has streaming TV")
    StreamingMovies: str = Field(..., description="Whether customer has streaming movies")
    Contract: str = Field(..., description="Type of contract")
    PaperlessBilling: str = Field(..., description="Whether customer has paperless billing (Yes/No)")
    PaymentMethod: str = Field(..., description="Payment method")
    MonthlyCharges: float = Field(..., ge=0, description="Monthly charges amount")
    TotalCharges: float = Field(..., ge=0, description="Total charges amount")


class ChurnPrediction(BaseModel):
    """
    Schema for churn prediction response.
    """
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "churn_prediction": "Yes",
                "churn_probability": 0.78,
                "confidence": "High"
            }
        }
    )
    
    churn_prediction: str = Field(..., description="Predicted churn status (Yes/No)")
    churn_probability: float = Field(..., ge=0, le=1, description="Probability of churn (0-1)")
    confidence: str = Field(..., description="Confidence level (Low/Medium/High)")


class HealthResponse(BaseModel):
    """
    Schema for health check response.
    """
    model_config = ConfigDict(
        protected_namespaces=(),  # Allow model_ prefixed fields
        json_schema_extra={
            "example": {
                "status": "healthy",
                "model_loaded": True,
                "model_name": "Random Forest"
            }
        }
    )
    
    status: str = Field(..., description="API status")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    model_name: Optional[str] = Field(None, description="Name of loaded model")
