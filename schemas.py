from pydantic import BaseModel,Field

class CreditCardTransaction(BaseModel):
    """
    Credit card transaction features for fraud detection.
    V1-V28 are PCA-transformed components from the original dataset.
    Time and Amount are the only raw features retained.
    """

    Time: float = Field(..., ge=0)
    Amount: float = Field(..., ge=0)

    V1: float = Field(...,allow_inf_nan=False)
    V2: float = Field(...,allow_inf_nan=False)
    V3: float = Field(...,allow_inf_nan=False)
    V4: float = Field(...,allow_inf_nan=False)
    V5: float = Field(...,allow_inf_nan=False)
    V6: float = Field(...,allow_inf_nan=False)
    V7: float = Field(...,allow_inf_nan=False)
    V8: float = Field(...,allow_inf_nan=False)
    V9: float = Field(...,allow_inf_nan=False)
    V10: float = Field(...,allow_inf_nan=False)
    V11: float = Field(...,allow_inf_nan=False)
    V12: float = Field(...,allow_inf_nan=False)
    V13: float = Field(...,allow_inf_nan=False)
    V14: float = Field(...,allow_inf_nan=False)
    V15: float = Field(...,allow_inf_nan=False)
    V16: float = Field(...,allow_inf_nan=False)
    V17: float = Field(...,allow_inf_nan=False)
    V18: float = Field(...,allow_inf_nan=False)
    V19: float = Field(...,allow_inf_nan=False)
    V20: float = Field(...,allow_inf_nan=False)
    V21: float = Field(...,allow_inf_nan=False)
    V22: float = Field(...,allow_inf_nan=False)
    V23: float = Field(...,allow_inf_nan=False)
    V24: float = Field(...,allow_inf_nan=False)
    V25: float = Field(...,allow_inf_nan=False)
    V26: float = Field(...,allow_inf_nan=False)
    V27: float = Field(...,allow_inf_nan=False)
    V28: float = Field(...,allow_inf_nan=False)


# Response Models

class PredictionResponse(BaseModel):
    """Response for individual fraud prediction."""
    is_fraud: bool = Field(..., description="True if transaction is predicted as fraudulent")
    probability: float = Field(..., ge=0.0, le=1.0, description="Fraud probability score (0.0 to 1.0)")


class HealthCheckResponse(BaseModel):
    """Response for health check endpoint."""
    status: str = Field(..., description="Service status")
    xgb_model_loaded: bool = Field(..., description="Whether XGBoost model is loaded")
    amount_scaler: bool = Field(..., description="Whether amount scaler is loaded")
    time_scaler: bool = Field(..., description="Whether time scaler is loaded")


class ErrorResponse(BaseModel):
    """Standard error response format."""
    detail: str = Field(..., description="Error message")