import io
import logging

import pandas as pd
import xgboost as xgb
from fastapi import status
from fastapi import APIRouter,HTTPException, Request, UploadFile, File, Response

from schemas import CreditCardTransaction, PredictionResponse, ErrorResponse
from preprocessing import preprocess, batch_preprocess, validate_input_file


logger = logging.getLogger(__name__)

router_v1 = APIRouter(prefix="/api/v1",tags=["v1"])

@router_v1.post(
    "/predict",
    response_model=PredictionResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid input"},
        500: {"model": ErrorResponse, "description": "Prediction failed"},
    }
)
def predict(request: Request, transaction: CreditCardTransaction) -> PredictionResponse:

    logger.info("Received a prediction request")

    try:

        logger.debug("Preprocessing the input transaction")

        input = preprocess(
            transaction = transaction,
            amount_scaler =  request.app.state.amount_scaler,
            time_scaler= request.app.state.time_scaler
        )

        logger.debug("Converting the input to DMatrix")

        dmatrix_input = xgb.DMatrix(input)

        logger.debug("Predicting the fraud probability")

        is_fraud = request.app.state.xgb_model.predict(dmatrix_input)[0]

        logger.info("Returning the prediction")

        return PredictionResponse(
            is_fraud=bool(is_fraud >= 0.5),
            probability=float(is_fraud)
        )
    except Exception as e:

        logger.error(f"Error in prediction: {str(e)}")

        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=" Internal Server Error.")

@router_v1.post("/batch-predict")
async def batch_predict(request: Request, file:UploadFile = File(...)) -> Response:

    logger.info("Received a batch prediction request")

    if not file.filename.endswith(".csv"):

        logger.error("Invalid file format")
        raise HTTPException(status_code = status.HTTP_400_BAD_REQUEST, detail = "Only CSV files are allowed.")

    try:

        logger.debug("Reading the input CSV file")

        content = await file.read()

        df = pd.read_csv(io.BytesIO(content),on_bad_lines='skip')

        validate_input_file(df)

        logger.debug("Preprocessing the input file")
        input_file = batch_preprocess(
            df = df,
            amount_scaler = request.app.state.amount_scaler,
            time_scaler = request.app.state.time_scaler
        )

        logger.debug("Converting the input file to DMatrix")
        input_dmatrix = xgb.DMatrix(input_file)

        logger.debug("Predicting the fraud probability")
        probs = request.app.state.xgb_model.predict(input_dmatrix)
        preds = (probs >= 0.5).astype(int)

        df["fraud_probability"] = probs
        df["prediction"] = preds

        buffer = io.StringIO()
        df.to_csv(buffer, index=False)

        logger.info("Returning the prediction")
        return Response(
            content=buffer.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=predictions.csv"}
        )

    except pd.errors.EmptyDataError:
        logger.error("Empty CSV file")
        raise HTTPException(status_code = status.HTTP_400_BAD_REQUEST, detail = "Empty CSV file.")

    except pd.errors.ParserError:
        logger.error("Invalid CSV format")
        raise HTTPException(status_code = status.HTTP_400_BAD_REQUEST, detail = "Invalid CSV format.")

    except ValueError as e:
        logger.error(f"Error in batch prediction: {str(e)}")
        raise HTTPException(status_code = status.HTTP_400_BAD_REQUEST, detail = str(e))
        
    except Exception as e:
        logger.error(f"Error in batch prediction: {str(e)}")
        raise HTTPException(status_code = status.HTTP_500_INTERNAL_SERVER_ERROR, detail = "Internal Server Error")
