# AI Modes Analysis for Hong Kong Stocks

An interactive full-stack project for comparing machine-learning approaches to Hong Kong stock-price prediction. It provides a FastAPI backend for downloading data and training models, plus a React dashboard for analysis, visualisation, and model comparison.

The project covers LSTM, GRU, and XGBoost models and includes precomputed datasets, trained model artifacts, and comparison reports.

> **Disclaimer:** This project is for research and educational purposes only. Model predictions are not financial advice and should not be used as the sole basis for investment decisions.

## Features

- Download historical daily data for Hong Kong-listed stocks and the Hang Seng Index (`^HSI`) through Yahoo Finance.
- Engineer technical and market features, including returns, moving averages, RSI, volatility, momentum, volume indicators, and HSI correlations.
- Train and persist LSTM, GRU, or XGBoost models for individual stocks.
- Generate a nine-panel stock analysis report for a trained model.
- Compare model performance across stocks and sectors using MAE, RMSE, R², and directional accuracy.
- Configure stock-to-sector mappings.
- View precomputed LSTM versus GRU experiment results in the Findings page.

## Technology Stack

### Backend

- Python
- FastAPI
- Uvicorn
- Yahoo Finance (`yfinance`)
- pandas and NumPy
- scikit-learn
- TensorFlow/Keras
- XGBoost
- Matplotlib and Seaborn

### Frontend

- React 19
- TypeScript
- React Router
- Axios
- React Select
- Create React App

## Repository Structure

```text
.
├── Data Analysis/
│   └── LSTM - GRU lookback_20/
│       ├── main.py                     # Precomputed experiment visualisation script
│       └── comparison_results/         # CSV summaries and comparison charts
├── stock-prediction-backend/
│   ├── stock-prediction-backend.py     # FastAPI application
│   ├── config/                        # Sector mappings
│   ├── dataset/                       # Downloaded HK stock CSV files
│   ├── hsi/                           # Hang Seng Index CSV data
│   ├── models/                        # Trained models and saved scalers
│   └── reports/                       # Generated analysis images
└── stock-prediction-frontend/
    ├── public/                        # Static assets
    ├── src/
    │   ├── components/                # Dashboard pages
    │   ├── App.tsx                    # Route configuration
    │   └── index.tsx                  # React entry point
    └── package.json
```

## Prerequisites

- Python 3.9 or newer
- Node.js and npm
- Internet access for Yahoo Finance data downloads
- Sufficient memory for TensorFlow model training

## Backend Setup

The backend uses relative paths for `dataset`, `hsi`, `models`, `reports`, and `config`, so start it from the backend directory.

```bash
cd stock-prediction-backend
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install fastapi uvicorn yfinance pandas numpy scikit-learn tensorflow xgboost h5py matplotlib seaborn
python stock-prediction-backend.py
```

The API will be available at:

- Backend: `http://localhost:8000`
- Interactive API documentation: `http://localhost:8000/docs`

## Frontend Setup

In a second terminal:

```bash
cd stock-prediction-frontend
npm install
npm start
```

Open `http://localhost:3000`.

The React components currently use `http://localhost:8000` as the API base URL.

## Using the Application

1. Start the backend and frontend.
2. Open **Data & Training**.
3. Download HSI data and one or more stock datasets.
4. Optionally adjust sector mappings.
5. Select a stock, model type, lookback period, and epoch count.
6. Train the model. LSTM and GRU training creates `.keras` and scaler files; XGBoost creates `.pkl` and scaler files.
7. Open **Stock Analysis** and generate charts for a trained and up-to-date model.
8. Open **Comparison Report** to compare model performance across available trained stocks.
9. Open **Findings** to review the precomputed LSTM versus GRU experiment.

The API treats a model as up to date only when the latest date in the current stock CSV matches the date range recorded during training.

## Main API Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/` | API health message |
| `GET` | `/api/stocks` | List downloaded stock datasets |
| `POST` | `/api/download_hsi` | Download Hang Seng Index data |
| `POST` | `/api/download` | Download one or more stock datasets |
| `GET` | `/api/sector_mapping` | Get sector assignments |
| `POST` | `/api/sector_mapping` | Update sector assignments |
| `POST` | `/api/train` | Train an LSTM, GRU, or XGBoost model |
| `GET` | `/api/model_status/{stock_code}` | Check model availability and freshness |
| `POST` | `/api/analyze` | Generate a stock analysis image |
| `GET` | `/api/basic_visualization/{stock_code}` | Generate basic stock visualisations |
| `GET` | `/api/comparison_report/{model_type}` | Generate a cross-stock comparison report |

## Model Workflow

- Default lookback: 20 trading days
- Default split: 70% training, 15% validation, 15% testing
- LSTM/GRU: sequence-based Keras models with early stopping
- XGBoost: flattened lookback sequences with a 100-estimator regressor
- Target: closing price
- Evaluation: MAE, RMSE, R², prediction tolerance, and directional accuracy

The precomputed comparison in `Data Analysis/LSTM - GRU lookback_20` uses a 20-day lookback and fixed experiment metrics to compare LSTM and GRU configurations at 30, 40, and 50 epochs.

## Rebuilding the Static Comparison Analysis

The standalone comparison script recreates charts and CSV results from the bundled experiment values.

```bash
cd "Data Analysis/LSTM - GRU lookback_20"
python main.py
```

Run it from this directory so the comparison output is written to `comparison_results/`.

## Development Notes

- The backend creates missing `dataset`, `hsi`, `models`, `reports`, and `config` directories automatically.
- Existing `.keras`, `.pkl`, `.csv`, and PNG artifacts are included for demonstration and faster reuse.
- Retrain a model after downloading newer data when the UI reports it as outdated.
- Yahoo Finance availability and column formats can affect downloads.
- Stock market data can contain missing values, splits, or corporate-action adjustments; validate the source data before interpreting results.