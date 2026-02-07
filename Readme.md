# Credit Card Fraud Detection API 

This project is a Credit Card Fraud Detection API built using **FastAPI** and **XGBoost**.
It provides endpoints for single transaction inference and batch inference using a trained machine learning model.

## Tech Stack

- Python 3.11+ (lower versions are not extensively tested but should work down to 3.9)
- `uv` package manager

**Backend**

- FastAPI , XGBoost , Pydantic , Pandas , NumPy , Scikit-learn , Uvicorn , Jinja2 , Docker

**Frontend**

- HTML , CSS , JavaScript , Bootstrap , JustValidate

## Features

- **Individual Transaction Prediction**: Real-time fraud detection for single transactions with probability scores
- **Batch Prediction**: Upload CSV files for bulk transaction analysis with downloadable results
- **Interactive UI**: Clean, responsive interface with Bootstrap modals and form validation
- **Quick Test Data**: Pre-populated test buttons for legitimate and fraudulent transactions
- **Error Handling**: User-friendly Toast notifications for errors and validation feedback
- **API Versioning**: Future-proof API design with versioned endpoints (`/api/v1/`)
- **Health Monitoring**: Built-in health check endpoint (`/ping`) for deployment monitoring
- **Docker Support**: Containerized deployment with optimized `uv` package manager
- **Model Artifacts Management**: Automatic loading and validation of ML models on startup
- **CORS Support**: Configured for cross-origin requests

## Description

**About the XGBoost Model**

The dataset is from Kaggle and it is a dataset of [Credit Card Fraud Detection](https://www.kaggle.com/mlg-ulb/creditcardfraud). 
The dataset is already partially preprocessed:

- Features `V1`–`V28` are PCA-transformed
- `Time` and `Amount` are scaled using `RobustScaler` from `sklearn.preprocessing`

The dataset is highly imbalanced, with only 0.172% of transactions labeled as fraudulent.
To address this imbalance, SMOTE (`imblearn.over_sampling`) is used to oversample the minority class during training.

The model is trained using `XGBClassifier` from **XGBoost** and persisted in native **XGBoost Booster** format to ensure compatibility and efficient loading during inference while the scalers are persisted using `pickle`.



**About the FastAPI Application**

The backend is implemented using **FastAPI** and exposes REST APIs for both single and batch inference.

All inference artifacts (model, scalers, thresholds) are loaded at application startup using FastAPI’s **lifespan context manager** and stored in the `app.state` object.

The APIs are versioned using `APIRouter` to allow:

* Backward compatibility
* Canary deployments
* Safe iteration of newer model versions

#### Available Endpoints

1. `/`
   Serves the frontend HTML interface.

2. `/ping`
   Health check endpoint for monitoring and orchestration systems.

3. `/api/v1/predict`
   Performs prediction for a single transaction and returns the fraud probability and classification.

4. `/api/v1/batch-predict`
   Accepts a CSV file and performs batch inference on multiple transactions.

Additional features:

* CORS middleware for cross-origin requests
* Centralized error handling and validation
* Input and output schemas defined using **Pydantic**
* OpenAPI documentation disabled in production (`openapi_url=None`, `docs_url=None`)

**About the Frontend**

The frontend is built using **HTML, CSS, JavaScript, Bootstrap** and **JustValidate**.
It provides a simple UI to submit transaction data and visualize prediction results using the backend APIs.


## Project Structure

```
XGBoost_FastAPI/
├── main.py                 # FastAPI application entry point with lifespan management
├── routes/
│   └── v1.py              # API v1 endpoints (predict, batch-predict)
├── schemas.py             # Pydantic models for request/response validation
├── preprocessing.py       # Data preprocessing and feature engineering
├── logging_config.py      # Logging configuration
├── models/                # ML model artifacts
│   ├── xgboost_model.json
│   ├── amount_scaler.pkl
│   └── time_scaler.pkl
├── templates/
│   └── predict.html       # Frontend UI template
├── static/
│   ├── js/
│   │   └── code.js        # Client-side validation and API calls
│   ├── bootstrap/         # Bootstrap CSS/JS files
│   └── just-validate/     # Form validation library
├── dockerfile             # Docker configuration for containerization
├── pyproject.toml         # Project dependencies (uv package manager)
└── uv.lock               # Locked dependency versions
```

## Usage

### Frontend Assets

Download the following dependencies:

* [Bootstrap 5](https://getbootstrap.com/docs/5.3/getting-started/download/)
* [JustValidate](https://unpkg.com/just-validate@latest/dist/just-validate.production.min.js)

Steps:

1. Unzip Bootstrap and place the contents under:

   ```
   static/bootstrap/dist/css
   static/bootstrap/dist/js
   ```
2. Copy the JustValidate script into:

   ```
   static/just-validate/just-validate.production.min.js
   ```

Alternatively, you can **skip manual downloads** and replace the local asset paths in
`templates/predict.html` with CDN links for Bootstrap and JustValidate.

---

### Running with Docker

1. **Build the image**:
   ```bash
   docker build -t xgboost-fastapi .
   ```
2. **Run the container**:
   ```bash
   docker run -p 8000:8000 xgboost-fastapi
   ```

## Logical Architecture

```mermaid

flowchart LR
    %% -------- Client Layer --------
    User[Browser / Client<br/>Bootstrap UI]
    CSV[CSV File Upload]

    %% -------- FastAPI App --------
    subgraph App[FastAPI Service]
        Router[API Router<br/>/api/v1]
        Preprocess[Preprocessing Layer<br/>Validation<br/>Scaling<br/>Feature Ordering]
        Model[XGBoost Model<br/>Booster]
        Response[Response Formatter<br/>Threshold Logic]
    end

    %% -------- Startup / Lifespan --------
    subgraph Startup[Application Startup]
        Start[Startup]
        LoadModel[Load XGBoost Model]
        LoadScalers[Load Robust Scalers]
        LoadThreshold[Load Decision Threshold]
        State[Artifacts stored in<br/>app.state]
    end

    %% -------- Online Inference --------
    User -->|HTTP Requests| Router
    Router --> Preprocess
    Preprocess --> Model
    Model --> Response
    Response -->|JSON Response| User

    %% -------- Batch Inference --------
    CSV --> Pandas[Pandas DataFrame]
    Pandas --> Preprocess
    Response -->|CSV Output| Output[Predictions CSV]

    %% -------- Startup Flow --------
    Start --> LoadModel --> LoadScalers --> LoadThreshold --> State
    State -.-> Preprocess
    State -.-> Model

```

## Lessons Learned

* **Model serialization compatibility matters**
  XGBoost models are sensitive to version mismatches. Training and inference environments must use compatible versions, and exporting models in native XGBoost format is safer than relying on pickle across versions.

* **Preprocessing is part of the model**
  Feature scaling and ordering must exactly match the training pipeline. Persisting and loading preprocessing artifacts (e.g., `RobustScaler`) is essential to ensure consistent predictions in production.

* **Threshold selection is a business decision**
  Classification thresholds are not fixed by the model. Adjusting thresholds based on confusion matrix analysis allows better control over false negatives, which is critical in fraud detection systems.

* **Batch inference has different constraints than online inference**
  Batch prediction requires careful handling of input validation, memory usage, and output formats (CSV), and benefits from clearly separated preprocessing logic.

* **Application startup is a critical phase**
  Loading models and artifacts during FastAPI’s lifespan phase avoids repeated I/O, reduces latency, and prevents runtime failures under load.

* **Separation of concerns improves maintainability**
  Isolating routing, preprocessing, schemas, and model logic significantly reduces complexity and makes the system easier to test and extend.

* **Logging is essential for observability**
  Adding structured logging during preprocessing and inference helps debug errors and prevents the model from becoming a black box in production.

* **Imbalanced datasets require careful evaluation**
  Accuracy alone is misleading for fraud detection. Metrics like recall, precision, and false negatives are more meaningful when evaluating model performance.

* **Simple architectures scale better initially**
  A clean FastAPI service with clear boundaries is easier to reason about and extend than prematurely introducing distributed systems.


## Acknowledgements

* [Regression ML End to End](https://github.com/anesriad/Regression_ML_EndtoEnd)





