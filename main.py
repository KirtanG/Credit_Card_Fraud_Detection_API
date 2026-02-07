
import os
import pickle
import pathlib
import logging

import uvicorn
import xgboost as xgb
from dotenv import load_dotenv
from fastapi import FastAPI,Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import HTMLResponse
from contextlib import asynccontextmanager

from routes.v1 import router_v1
from logging_config import setup_logging
from schemas import HealthCheckResponse

load_dotenv()

ROOT_PATH = pathlib.Path(__file__).parent.resolve()

allowed_origins = [
    "http://localhost",
    "http://127.0.0.1",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]

template = Jinja2Templates(directory="templates")

setup_logging(log_level=logging.INFO)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app:FastAPI):
    """
        The LifeSpan functions loads all the required artifacts at the start of the server lifecycle.
    """
    # load the base directory with artifacts
    base_dir = ROOT_PATH / os.getenv("ARTIFACTS_DIR","artifacts")

    # the path of individual models
    model_path = base_dir / "xgboost_model.json"
    amount_scaler_path = base_dir / "amount_scaler.pkl"
    time_scaler_path = base_dir / "time_scaler.pkl"

    # Check for existing models
    for path in [model_path,amount_scaler_path,time_scaler_path]:
        logger.info(f"Checking for artifact: {path}")
        if not path.exists() or not path.is_file():
            logger.error(f"Missing artifact: {path}")
            raise RuntimeError(f"Missing artifact:{path}")
    
    # Load all the models individually
    xgb_model = xgb.Booster()

    logger.debug("Loading the XGBoost model")
    xgb_model.load_model(model_path)

    app.state.xgb_model = xgb_model

    logger.debug("Loading the amount scaler")
    with amount_scaler_path.open("rb") as f:
        app.state.amount_scaler = pickle.load(f)

    logger.debug("Loading the time scaler")
    with time_scaler_path.open("rb") as f:
        app.state.time_scaler = pickle.load(f)

    yield

    logger.info("Shutting down the server")


# Disabled the docs urls
app = FastAPI(
    lifespan=lifespan,
    title="Credit Card Fraud Detection",
    version="1.0.0",
    description="API for Credit Card Fraud Detection",
    openapi_url=None,
    docs_url=None,
    redoc_url=None
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins = allowed_origins,
    allow_credentials = True,
    allow_methods = ["*"],
    allow_headers = ["*"]
)

app.include_router(router_v1)

app.mount("/static", StaticFiles(directory=ROOT_PATH / "static"), name="static")

@app.get("/")
def index(request:Request) -> HTMLResponse:
    return template.TemplateResponse("predict.html",{
        "request":request
    })

@app.get("/ping", response_model=HealthCheckResponse)
def health_check() -> HealthCheckResponse:
    return HealthCheckResponse(
        status="ok",
        xgb_model_loaded=hasattr(app.state, "xgb_model"),
        amount_scaler=hasattr(app.state, "amount_scaler"),
        time_scaler=hasattr(app.state, "time_scaler")
    )

if __name__ == "__main__":
    uvicorn.run(app=app,host="127.0.0.1",port=8000)