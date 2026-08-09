# main.py
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from typing import List, Optional, Dict
from datetime import datetime, timedelta
import yfinance as yf
import pandas as pd
import numpy as np
import os
from pathlib import Path
import json
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, confusion_matrix
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam
import h5py
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pickle
import warnings
warnings.filterwarnings('ignore')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

app = FastAPI(title="Stock Prediction API")

MODEL_TYPES = {
    'LSTM': 'lstm',
    'GRU': 'gru', 
    'XGBOOST': 'xgboost'
}

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration
DATA_PATH = "./dataset"
HSI_PATH = "./hsi"
MODELS_PATH = "./models"
REPORTS_PATH = "./reports"
SECTOR_CONFIG_PATH = "./config"

# Create directories
for path in [DATA_PATH, HSI_PATH, MODELS_PATH, REPORTS_PATH, SECTOR_CONFIG_PATH]:
    Path(path).mkdir(parents=True, exist_ok=True)

# Global storage for trained models
trained_models = {}
hsi_data = None

# Stock code to name mapping
STOCK_NAMES = {
    "0700.HK": "Tencent Holdings",
    "9988.HK": "Alibaba Group",
    "1810.HK": "Xiaomi Corporation",
    "0005.HK": "HSBC Holdings",
    "0939.HK": "China Construction Bank",
    "3988.HK": "Bank of China",
    "1929.HK": "Chow Tai Fook",
    "2020.HK": "Anta Sports",
    "0688.HK": "China Overseas Land & Investment",
    "0388.HK": "Hong Kong Exchanges and Clearing",
    "1299.HK": "AIA Group",
    "0669.HK": "Techtronic Industries Co Ltd",
    "9633.HK": "JD.com",
    "2388.HK": "BOC Hong Kong Holdings Ltd",
    "2888.HK": "Standard Chartered PLC",
    "^HSI": "Hang Seng Index"
}

# Default sector mapping
DEFAULT_SECTOR_MAPPING = {
    "Technology": ["0700.HK", "9988.HK", "1810.HK"],
    "Financial": ["0005.HK", "2888.HK", "2388.HK"],
    "Consumer": ["0669.HK", "2020.HK", "0688.HK"],
}

# Pydantic models
class DownloadRequest(BaseModel):
    stock_codes: List[str]
    date_from: Optional[str] = None
    date_to: Optional[str] = None

class TrainRequest(BaseModel):
    stock_code: str
    model_type: str = "lstm"  # lstm, gru, xgboost
    lookback: Optional[int] = 20
    epochs: Optional[int] = 50

class SectorMappingRequest(BaseModel):
    sector_mapping: Dict[str, List[str]]

class StockInfo(BaseModel):
    code: str
    name: str
    sector: Optional[str] = None
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    records: Optional[int] = None

class AnalyzeRequest(BaseModel):
    stock_code: str
    model_type: str = "lstm"

# ==================== Helper Functions ====================

def mae(y_true, y_pred):
    return tf.keras.metrics.mae(y_true, y_pred)

def mse(y_true, y_pred):
    return tf.keras.metrics.mse(y_true, y_pred)

def load_sector_mapping():
    """Load sector mapping from CSV"""
    mapping_file = f"{SECTOR_CONFIG_PATH}/sector_mapping.csv"
    if os.path.exists(mapping_file):
        df = pd.read_csv(mapping_file)
        sector_mapping = {}
        for sector in df['sector'].unique():
            stocks = df[df['sector'] == sector]['stock_code'].tolist()
            sector_mapping[sector] = stocks
        return sector_mapping
    return DEFAULT_SECTOR_MAPPING

def save_sector_mapping(sector_mapping: Dict[str, List[str]]):
    """Save sector mapping to CSV"""
    records = []
    for sector, stocks in sector_mapping.items():
        for stock in stocks:
            records.append({'sector': sector, 'stock_code': stock})
    
    df = pd.DataFrame(records)
    df.to_csv(f"{SECTOR_CONFIG_PATH}/sector_mapping.csv", index=False)

def get_stock_sector(stock_code: str):
    """Get sector for a stock code"""
    sector_mapping = load_sector_mapping()
    for sector, stocks in sector_mapping.items():
        if stock_code in stocks:
            return sector
    return "Other"

def load_hsi_data():
    """Load Hang Seng Index data"""
    global hsi_data
    hsi_path = f"{HSI_PATH}/^HSI.csv"
    if os.path.exists(hsi_path):
        hsi_data = pd.read_csv(hsi_path, index_col=0, parse_dates=True)
        # Add HSI technical indicators
        hsi_data['HSI_Returns'] = hsi_data['Close'].pct_change()
        hsi_data['HSI_Log_Returns'] = np.log(hsi_data['Close'] / hsi_data['Close'].shift(1))
        hsi_data['HSI_MA5'] = hsi_data['Close'].rolling(window=5).mean()
        hsi_data['HSI_MA10'] = hsi_data['Close'].rolling(window=10).mean()
        hsi_data['HSI_MA20'] = hsi_data['Close'].rolling(window=20).mean()
        hsi_data['HSI_Volatility'] = hsi_data['Close'].pct_change().rolling(window=5).std()
        hsi_data['HSI_High_Low_Ratio'] = hsi_data['High'] / hsi_data['Low']
        print(f"✓ HSI data loaded: {len(hsi_data)} records")
        return True
    print("⚠️ HSI data not found")
    return False

def load_trained_model(stock_code: str, model_type: str):
    """Load a trained model and its scalers"""
    try:
        import pickle
        
        if model_type == 'xgboost':
            model_path = f"{MODELS_PATH}/{stock_code}_xgboost.pkl"
            scaler_path = f"{MODELS_PATH}/{stock_code}_xgboost_scalers.pkl"
            
            if not os.path.exists(model_path):
                return None
            
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
        else:
            model_path = f"{MODELS_PATH}/{stock_code}_{model_type}.keras"
            scaler_path = f"{MODELS_PATH}/{stock_code}_{model_type}_scalers.pkl"
            
            if not os.path.exists(model_path):
                return None
            
            model = tf.keras.models.load_model(model_path)
        
        # Load scalers and training info
        with open(scaler_path, 'rb') as f:
            scalers = pickle.load(f)
        
        return {
            'model': model,
            'scaler_X': scalers['scaler_X'],
            'scaler_y': scalers['scaler_y'],
            'available_features': scalers['available_features'],
            'lookback': scalers['lookback'],
            'model_type': model_type,
            'history': scalers.get('history', None),
            'training_info': scalers.get('training_info', None)  # 加載訓練信息
        }
    except Exception as e:
        print(f"Error loading model for {stock_code}: {str(e)}")
        return None

def add_technical_indicators(df, hsi_data=None):
    """Add technical indicators"""
    # Stock returns
    df['Returns'] = df['Close'].pct_change()
    df['Log_Returns'] = np.log(df['Close'] / df['Close'].shift(1))
    
    # Price features
    df['High_Low_Ratio'] = df['High'] / df['Low']
    df['Close_Open_Ratio'] = df['Close'] / df['Open']
    df['Price_Position'] = (df['Close'] - df['Low']) / (df['High'] - df['Low'])
    
    # Moving averages
    df['MA5'] = df['Close'].rolling(window=5).mean().shift(1)
    df['MA10'] = df['Close'].rolling(window=10).mean().shift(1)
    df['MA20'] = df['Close'].rolling(window=20).mean().shift(1)
    
    # Volume indicators
    df['Volume_Change'] = df['Volume'].pct_change()
    df['Volume_MA5'] = df['Volume'].rolling(window=5).mean()
    
    # Volatility
    df['Volatility'] = df['High'] / df['Low'] - 1
    
    # Momentum indicators
    df['Momentum_5'] = df['Close'] / df['Close'].shift(5) - 1
    df['Momentum_10'] = df['Close'] / df['Close'].shift(10) - 1
    
    # RSI
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    
    # Add HSI features if available
    if hsi_data is not None and 'HSI_Close' not in df.columns:
        hsi_features = ['Close', 'HSI_Returns', 'HSI_Log_Returns', 'HSI_MA5', 'HSI_MA10', 'HSI_MA20', 'HSI_Volatility', 'HSI_High_Low_Ratio']
        available_features = [col for col in hsi_features if col in hsi_data.columns]
        if available_features:
            df_hsi_subset = hsi_data[available_features]
            df_hsi_subset.rename(columns={'Close': 'HSI_Close'}, inplace=True)
            df = df.join(df_hsi_subset, how='inner')
            
            # Stock-HSI relationships
            df['Stock_HSI_Ratio'] = df['Close'] / df['HSI_Close']
            df['Stock_HSI_Correlation'] = df['Close'].rolling(window=20).corr(df['HSI_Close'])
            df['Stock_vs_HSI_Return'] = df['Returns'] - df['HSI_Returns']
            df['Stock_HSI_Spread'] = df['Close'] - df['HSI_Close']
            
            # HSI RSI
            hsi_delta = df['HSI_Close'].diff()
            hsi_gain = (hsi_delta.where(hsi_delta > 0, 0)).rolling(window=14).mean()
            hsi_loss = (-hsi_delta.where(hsi_delta < 0, 0)).rolling(window=14).mean()
            hsi_rs = hsi_gain / hsi_loss
            df['HSI_RSI'] = 100 - (100 / (1 + hsi_rs))
    
    df.dropna(inplace=True)
    return df

def create_sequences(data, target, lookback):
    """Create time series sequences"""
    X, y = [], []
    for i in range(lookback, len(data)):
        X.append(data[i-lookback:i])
        y.append(target[i])
    return np.array(X), np.array(y)

def build_lstm_model(input_shape, model_type='lstm', lstm_units=50, dropout_rate=0.2):
    """Build LSTM or GRU model"""
    model = Sequential()
    
    if model_type == 'lstm':
        model.add(LSTM(lstm_units, return_sequences=True, input_shape=input_shape))
        model.add(Dropout(dropout_rate))
        model.add(LSTM(lstm_units, return_sequences=False))
        model.add(Dropout(dropout_rate))
    elif model_type == 'gru':
        from tensorflow.keras.layers import GRU
        model.add(GRU(lstm_units, return_sequences=True, input_shape=input_shape))
        model.add(Dropout(dropout_rate))
        model.add(GRU(lstm_units, return_sequences=False))
        model.add(Dropout(dropout_rate))
    
    model.add(Dense(25, activation='relu'))
    model.add(Dropout(dropout_rate))
    model.add(Dense(1))
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='mse',
        metrics=[tf.keras.metrics.MeanAbsoluteError()]
    )
    return model

def train_xgboost_model(X_train, y_train, X_val, y_val, X_test, y_test, scaler_y):
    """Train XGBoost model for stock prediction"""
    
    # 將 3D 序列數據轉換為 2D（XGBoost 需要 2D 輸入）
    n_samples, n_timesteps, n_features = X_train.shape
    X_train_2d = X_train.reshape(n_samples, n_timesteps * n_features)
    X_val_2d = X_val.reshape(X_val.shape[0], X_val.shape[1] * X_val.shape[2])
    X_test_2d = X_test.reshape(X_test.shape[0], X_test.shape[1] * X_test.shape[2])
    
    # 訓練 XGBoost 模型
    model = xgb.XGBRegressor(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        early_stopping_rounds=10,
        eval_metric='mae'
    )
    
    model.fit(
        X_train_2d, y_train.flatten(),
        eval_set=[(X_val_2d, y_val.flatten())],
        verbose=False
    )
    
    # 預測
    predictions = model.predict(X_test_2d)
    predictions = predictions.reshape(-1, 1)
    predictions = scaler_y.inverse_transform(predictions)
    y_test_actual = scaler_y.inverse_transform(y_test)
    
    # 計算指標
    mae = float(mean_absolute_error(y_test_actual, predictions))
    rmse = float(np.sqrt(mean_squared_error(y_test_actual, predictions)))
    r2 = float(r2_score(y_test_actual, predictions))
    
    return model, {'mae': mae, 'rmse': rmse, 'r2': r2}, predictions, y_test_actual

def generate_basic_visualization(stock_code: str, df: pd.DataFrame):
    """Generate basic visualization similar to basic_visualization.ipynb"""
    fig = plt.figure(figsize=(16, 14))
    
    dates = df.index.values
    high_values = df['High'].values.flatten()
    low_values = df['Low'].values.flatten()
    close_values = df['Close'].values.flatten()
    open_values = df['Open'].values.flatten()
    
    # Chart 1: Stock Price Trend
    ax1 = plt.subplot(4, 2, (1, 2))
    ax1.fill_between(dates, high_values, low_values, alpha=0.2, color='gray', label='Daily High-Low Range')
    ax1.plot(dates, close_values, color='blue', linewidth=2, label='Close Price')
    ax1.plot(dates, open_values, color='green', linestyle='--', alpha=0.7, label='Open Price')
    ax1.set_title(f'{stock_code} - 1-Year Stock Price Trend', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Price (HKD)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Chart 2: Trading Volume
    ax2 = plt.subplot(4, 2, (3, 4))
    volume_values = df['Volume'].values.flatten()
    colors = ['red' if close_values[i] < open_values[i] else 'green' for i in range(len(df))]
    ax2.bar(dates, volume_values, color=colors, alpha=0.6, width=0.8)
    ax2.set_title('Daily Trading Volume (Red: Down Day, Green: Up Day)', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Volume')
    ax2.set_xlabel('Date')
    ax2.grid(True, alpha=0.3)
    
    # Chart 3: Moving Averages
    ax3 = plt.subplot(4, 2, 5)
    df['MA20'] = df['Close'].rolling(window=20).mean()
    df['MA50'] = df['Close'].rolling(window=50).mean()
    df['MA200'] = df['Close'].rolling(window=200).mean()
    
    ax3.plot(dates, df['Close'].values.flatten(), label='Close Price', linewidth=1, alpha=0.7)
    ax3.plot(dates, df['MA20'].values.flatten(), label='20-day MA', linewidth=2)
    ax3.plot(dates, df['MA50'].values.flatten(), label='50-day MA', linewidth=2)
    ax3.plot(dates, df['MA200'].values.flatten(), label='200-day MA', linewidth=2)
    ax3.set_title('Moving Average Analysis', fontsize=14, fontweight='bold')
    ax3.set_ylabel('Price (HKD)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Chart 4: Volatility Analysis
    ax4 = plt.subplot(4, 2, 6)
    df['Daily_Range'] = (df['High'] - df['Low']) / df['Close'] * 100
    daily_range_values = df['Daily_Range'].values.flatten()
    
    ax4.bar(dates, daily_range_values, color='orange', alpha=0.6, width=0.8)
    ax4.axhline(y=df['Daily_Range'].mean(), color='red', linestyle='--', 
                label=f'Avg Volatility: {df["Daily_Range"].mean():.2f}%')
    ax4.set_title('Daily Volatility (High-Low)/Close %', fontsize=14, fontweight='bold')
    ax4.set_ylabel('Volatility %')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # Chart 5: Return Distribution
    ax5 = plt.subplot(4, 2, 7)
    df['Returns'] = df['Close'].pct_change() * 100
    returns_values = df['Returns'].dropna().values.flatten()
    
    ax5.hist(returns_values, bins=50, color='steelblue', edgecolor='black', alpha=0.7)
    ax5.axvline(x=0, color='red', linestyle='--', linewidth=2)
    ax5.axvline(x=df['Returns'].mean(), color='green', linestyle='--', 
                label=f'Avg Return: {df["Returns"].mean():.2f}%')
    ax5.set_title('Daily Return Distribution', fontsize=14, fontweight='bold')
    ax5.set_xlabel('Return %')
    ax5.set_ylabel('Frequency')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # Chart 6: Cumulative Return
    ax6 = plt.subplot(4, 2, 8)
    df['Cumulative_Returns'] = (1 + df['Returns']/100).cumprod() * 100 - 100
    cumulative_values = df['Cumulative_Returns'].values.flatten()
    
    ax6.fill_between(dates, 0, cumulative_values, alpha=0.3)
    ax6.plot(dates, cumulative_values, color='darkgreen', linewidth=2)
    ax6.set_title('Cumulative Return (%)', fontsize=14, fontweight='bold')
    ax6.set_xlabel('Date')
    ax6.set_ylabel('Cumulative Return %')
    ax6.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    plot_path = f"{REPORTS_PATH}/{stock_code}_basic.png"
    plt.savefig(plot_path, dpi=100, bbox_inches='tight')
    plt.close()
    
    return plot_path

# ==================== API Endpoints ====================

@app.get("/")
async def root():
    return {"message": "Stock Prediction API", "status": "running"}

@app.get("/api/stocks")
async def get_all_stocks():
    """Get list of all downloaded stocks with details"""
    stock_files = [f.replace('.csv', '') for f in os.listdir(DATA_PATH) if f.endswith('.csv')]
    stocks_info = []
    
    for stock_code in stock_files:
        file_path = f"{DATA_PATH}/{stock_code}.csv"
        if os.path.exists(file_path):
            df = pd.read_csv(file_path, index_col=0, parse_dates=True)
            stocks_info.append(StockInfo(
                code=stock_code,
                name=STOCK_NAMES.get(stock_code, stock_code),
                sector=get_stock_sector(stock_code),
                date_from=df.index[0].strftime("%Y-%m-%d"),
                date_to=df.index[-1].strftime("%Y-%m-%d"),
                records=len(df)
            ))
    
    return {"stocks": [info.dict() for info in stocks_info]}

@app.post("/api/download_hsi")
async def download_hsi(request: DownloadRequest):
    """Download Hang Seng Index data separately"""
    try:
        end_date = request.date_to if request.date_to else datetime.now().strftime("%Y-%m-%d")
        start_date = request.date_from if request.date_from else (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
        
        print(f"Downloading HSI data from {start_date} to {end_date}...")
        df = yf.download("^HSI", start=start_date, end=end_date, progress=False)
        
        if df.empty:
            return {"status": "error", "message": "No HSI data downloaded"}
        
        # Handle multi-level columns
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        
        # Save to HSI directory
        file_path = f"{HSI_PATH}/^HSI.csv"
        df.to_csv(file_path)
        
        # Load HSI data into memory
        load_hsi_data()
        
        return {
            "status": "success",
            "message": "HSI data downloaded successfully",
            "records": len(df),
            "date_range": {"from": start_date, "to": end_date}
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/download")
async def download_stocks(request: DownloadRequest):
    """Download stock data"""
    try:
        end_date = request.date_to if request.date_to else datetime.now().strftime("%Y-%m-%d")
        start_date = request.date_from if request.date_from else (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
        
        downloaded = []
        failed = []
        
        for stock_code in request.stock_codes:
            try:
                print(f"Downloading {stock_code}...")
                df = yf.download(stock_code, start=start_date, end=end_date, progress=False)
                
                if df.empty:
                    failed.append(stock_code)
                    continue
                
                # Handle multi-level columns
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                
                # Save to CSV
                file_path = f"{DATA_PATH}/{stock_code}.csv"
                df.to_csv(file_path)
                downloaded.append(stock_code)
                print(f"✓ Downloaded {stock_code}")
                
            except Exception as e:
                failed.append(stock_code)
                print(f"✗ Failed to download {stock_code}: {e}")
        
        # Ensure HSI data is loaded for analysis
        if hsi_data is None:
            load_hsi_data()
        
        return {
            "status": "success",
            "downloaded": downloaded,
            "failed": failed,
            "date_range": {"from": start_date, "to": end_date}
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/sector_mapping")
async def update_sector_mapping(request: SectorMappingRequest):
    """Update sector mapping configuration"""
    try:
        save_sector_mapping(request.sector_mapping)
        return {"status": "success", "message": "Sector mapping saved successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/sector_mapping")
async def get_sector_mapping():
    """Get current sector mapping"""
    return {"sector_mapping": load_sector_mapping()}

@app.post("/api/train")
async def train_model(request: TrainRequest):
    """Train model for a specific stock"""
    global trained_models
    
    try:
        # Load stock data
        file_path = f"{DATA_PATH}/{request.stock_code}.csv"
        if not os.path.exists(file_path):
            raise HTTPException(status_code=404, detail=f"Stock data for {request.stock_code} not found")
        
        df = pd.read_csv(file_path, index_col=0, parse_dates=True)
        
        # 獲取數據日期範圍
        data_date_from = df.index[0].strftime("%Y-%m-%d")
        data_date_to = df.index[-1].strftime("%Y-%m-%d")
        data_records = len(df)
        
        # Load HSI data if available
        if hsi_data is None:
            load_hsi_data()
        
        # Add technical indicators
        df = add_technical_indicators(df, hsi_data)
        
        # Prepare features
        feature_columns = [
            'Open', 'High', 'Low', 'Volume', 'Returns', 'Log_Returns',
            'High_Low_Ratio', 'Close_Open_Ratio', 'Price_Position', 'Volatility',
            'MA5', 'MA10', 'MA20', 'Volume_MA5', 'Momentum_5', 'Momentum_10', 'RSI'
        ]
        
        # Add HSI features if available
        if hsi_data is not None:
            hsi_features = ['HSI_Close', 'HSI_Returns', 'Stock_HSI_Ratio', 'Stock_HSI_Correlation', 'Stock_HSI_Spread', 'HSI_RSI']
            feature_columns.extend([f for f in hsi_features if f in df.columns])
        
        available_features = [col for col in feature_columns if col in df.columns]
        
        # Normalize data
        scaler_X = MinMaxScaler()
        scaler_y = MinMaxScaler()
        
        X_data = scaler_X.fit_transform(df[available_features])
        y_data = scaler_y.fit_transform(df[['Close']])
        
        # Create sequences
        lookback = request.lookback
        X, y = create_sequences(X_data, y_data, lookback)
        
        if len(X) < 30:
            raise HTTPException(status_code=400, detail="Insufficient data for training")
        
        # Split data
        n = len(X)
        train_size = int(n * 0.7)
        val_size = int(n * 0.15)
        
        X_train = X[:train_size]
        y_train = y[:train_size]
        X_val = X[train_size:train_size+val_size]
        y_val = y[train_size:train_size+val_size]
        X_test = X[train_size+val_size:]
        y_test = y[train_size+val_size:]
        
        # Train based on model type
        if request.model_type == 'xgboost':
            # Convert 3D to 2D for XGBoost
            X_train_2d = X_train.reshape(X_train.shape[0], X_train.shape[1] * X_train.shape[2])
            X_val_2d = X_val.reshape(X_val.shape[0], X_val.shape[1] * X_val.shape[2])
            X_test_2d = X_test.reshape(X_test.shape[0], X_test.shape[1] * X_test.shape[2])
            
            # Train XGBoost model
            model = xgb.XGBRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                eval_metric='mae'
            )
            
            model.fit(
                X_train_2d, y_train.flatten(),
                eval_set=[(X_val_2d, y_val.flatten())],
                verbose=False
            )
            
            # Predict and evaluate
            predictions = model.predict(X_test_2d)
            predictions = predictions.reshape(-1, 1)
            predictions = scaler_y.inverse_transform(predictions)
            y_test_actual = scaler_y.inverse_transform(y_test)
            
            mae = float(mean_absolute_error(y_test_actual, predictions))
            rmse = float(np.sqrt(mean_squared_error(y_test_actual, predictions)))
            r2 = float(r2_score(y_test_actual, predictions))
            metrics = {'mae': mae, 'rmse': rmse, 'r2': r2}
            
            history_dict = None
            
            # Save XGBoost model using pickle
            model_path = f"{MODELS_PATH}/{request.stock_code}_xgboost.pkl"
            with open(model_path, 'wb') as f:
                pickle.dump(model, f)
        else:
            # Build and train LSTM/GRU model
            input_shape = (X_train.shape[1], X_train.shape[2])
            model = build_lstm_model(input_shape, request.model_type)
            
            early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
            
            history = model.fit(
                X_train, y_train,
                batch_size=32,
                epochs=request.epochs,
                validation_data=(X_val, y_val),
                callbacks=[early_stopping],
                verbose=1,
                shuffle=False
            )
            
            history_dict = {
                'loss': history.history['loss'],
                'val_loss': history.history['val_loss'],
                'mae': history.history.get('mae', []),
                'val_mae': history.history.get('val_mae', [])
            }
            
            # Evaluate model
            predictions = model.predict(X_test, verbose=0)
            predictions = scaler_y.inverse_transform(predictions)
            y_test_actual = scaler_y.inverse_transform(y_test)
            
            mae = float(mean_absolute_error(y_test_actual, predictions))
            rmse = float(np.sqrt(mean_squared_error(y_test_actual, predictions)))
            r2 = float(r2_score(y_test_actual, predictions))
            metrics = {'mae': mae, 'rmse': rmse, 'r2': r2}
            
            # Save model using .keras format
            model_path = f"{MODELS_PATH}/{request.stock_code}_{request.model_type}.keras"
            model.save(model_path)
        
        # 保存訓練信息，包括數據日期範圍
        training_info = {
            'model_type': request.model_type,
            'stock_code': request.stock_code,
            'trained_at': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'data_date_from': data_date_from,
            'data_date_to': data_date_to,
            'data_records': data_records,
            'lookback': lookback,
            'epochs': request.epochs if request.model_type != 'xgboost' else None,
            'metrics': metrics
        }
        
        # Save scalers and training history
        scaler_path = f"{MODELS_PATH}/{request.stock_code}_{request.model_type}_scalers.pkl"
        with open(scaler_path, 'wb') as f:
            pickle.dump({
                'scaler_X': scaler_X,
                'scaler_y': scaler_y,
                'available_features': available_features,
                'lookback': lookback,
                'model_type': request.model_type,
                'history': history_dict if request.model_type != 'xgboost' else None,
                'training_info': training_info  # 添加訓練信息
            }, f)
        
        # Store model info in memory
        model_key = f"{request.stock_code}_{request.model_type}"
        trained_models[model_key] = {
            'model': model,
            'history': history_dict if request.model_type != 'xgboost' else None,
            'scaler_X': scaler_X,
            'scaler_y': scaler_y,
            'df': df,
            'available_features': available_features,
            'lookback': lookback,
            'model_type': request.model_type,
            'stock_code': request.stock_code,
            'metrics': metrics,
            'training_info': training_info  # 添加訓練信息
        }
        
        return {
            "status": "success",
            "stock_code": request.stock_code,
            "model_type": request.model_type,
            "metrics": metrics,
            "training_info": training_info,
            "training_samples": len(X_train),
            "test_samples": len(X_test)
        }
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"Training error: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
 
@app.get("/api/basic_visualization/{stock_code}")
async def basic_visualization(stock_code: str):
    """Generate basic visualization report (EDA)"""
    try:
        file_path = f"{DATA_PATH}/{stock_code}.csv"
        if not os.path.exists(file_path):
            raise HTTPException(status_code=404, detail=f"Stock data for {stock_code} not found")
        
        df = pd.read_csv(file_path, index_col=0, parse_dates=True)
        
        # Generate basic visualization
        plot_path = generate_basic_visualization(stock_code, df)
        
        return FileResponse(plot_path, media_type="image/png", filename=f"{stock_code}_basic.png")
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/analyze")
async def analyze_stock(request: AnalyzeRequest):
    """Generate comprehensive analysis report with 9 graphs"""
    try:
        model_key = f"{request.stock_code}_{request.model_type}"
        
        if model_key not in trained_models:
            # Try to load model if not in memory
            model_info = load_trained_model(request.stock_code, request.model_type)
            if model_info is None:
                raise HTTPException(status_code=404, detail=f"Model for {request.stock_code} ({request.model_type}) not found. Please train first.")
            
            # Load stock data
            file_path = f"{DATA_PATH}/{request.stock_code}.csv"
            if not os.path.exists(file_path):
                raise HTTPException(status_code=404, detail=f"Stock data for {request.stock_code} not found")
            
            df = pd.read_csv(file_path, index_col=0, parse_dates=True)
            
            if hsi_data is None:
                load_hsi_data()
            
            df = add_technical_indicators(df, hsi_data)
            
            trained_models[model_key] = {
                'model': model_info['model'],
                'history': model_info.get('history'),  # 確保 history 被加載
                'scaler_X': model_info['scaler_X'],
                'scaler_y': model_info['scaler_y'],
                'df': df,
                'available_features': model_info['available_features'],
                'lookback': model_info['lookback'],
                'model_type': request.model_type,
                'stock_code': request.stock_code,
                'metrics': {}
            }
        
        model_info = trained_models[model_key]
        df = model_info['df']
        lookback = model_info.get('lookback', 20)
        available_features = model_info['available_features']
        model_type = model_info['model_type']
        
        # Prepare data
        X_data = model_info['scaler_X'].transform(df[available_features])
        y_data = model_info['scaler_y'].transform(df[['Close']])
        
        X, y = create_sequences(X_data, y_data, lookback)
        
        # Split data
        n = len(X)
        train_size = int(n * 0.7)
        val_size = int(n * 0.15)
        
        X_train = X[:train_size]
        y_train = y[:train_size]
        X_val = X[train_size:train_size+val_size]
        y_val = y[train_size:train_size+val_size]
        X_test = X[train_size+val_size:]
        y_test = y[train_size+val_size:]
        
        # Predict based on model type
        if model_type == 'xgboost':
            # Convert to 2D for XGBoost
            X_train_2d = X_train.reshape(X_train.shape[0], X_train.shape[1] * X_train.shape[2])
            X_val_2d = X_val.reshape(X_val.shape[0], X_val.shape[1] * X_val.shape[2])
            X_test_2d = X_test.reshape(X_test.shape[0], X_test.shape[1] * X_test.shape[2])
            
            train_predict = model_info['model'].predict(X_train_2d).reshape(-1, 1)
            val_predict = model_info['model'].predict(X_val_2d).reshape(-1, 1)
            test_predict = model_info['model'].predict(X_test_2d).reshape(-1, 1)
        else:
            train_predict = model_info['model'].predict(X_train, verbose=0)
            val_predict = model_info['model'].predict(X_val, verbose=0)
            test_predict = model_info['model'].predict(X_test, verbose=0)
        
        # Inverse transform
        train_predict = model_info['scaler_y'].inverse_transform(train_predict)
        val_predict = model_info['scaler_y'].inverse_transform(val_predict)
        test_predict = model_info['scaler_y'].inverse_transform(test_predict)
        
        y_train_actual = model_info['scaler_y'].inverse_transform(y_train)
        y_val_actual = model_info['scaler_y'].inverse_transform(y_val)
        y_test_actual = model_info['scaler_y'].inverse_transform(y_test)
        
        # Get dates
        dates = df.index[lookback:]
        train_dates = dates[:train_size]
        val_dates = dates[train_size:train_size+val_size]
        test_dates = dates[train_size+val_size:]
        
        # Calculate errors
        errors = y_test_actual - test_predict
        abs_errors = np.abs(errors)
        pct_errors = (errors / y_test_actual) * 100
        abs_pct_errors = np.abs(pct_errors)
        
        # Calculate direction accuracy
        actual_direction = np.sign(np.diff(y_test_actual.flatten()))
        pred_direction = np.sign(np.diff(test_predict.flatten()))
        min_len = min(len(actual_direction), len(pred_direction))
        direction_accuracy = np.mean(actual_direction[:min_len] == pred_direction[:min_len]) * 100
        
        # Generate plot
        plot_path = f"{REPORTS_PATH}/{request.stock_code}_{model_type}_analysis.png"
        
        # Ensure directory exists
        Path(REPORTS_PATH).mkdir(parents=True, exist_ok=True)
        
        # Create comprehensive 3x3 plot
        fig, axes = plt.subplots(3, 3, figsize=(20, 16))
        fig.suptitle(f'{request.stock_code} - {model_type.upper()} Stock Prediction Complete Analysis Report', 
                     fontsize=16, fontweight='bold')
        
        # 1. Training loss curve
        ax1 = axes[0, 0]
        
        # 檢查是否有訓練歷史數據
        if model_type != 'xgboost' and 'history' in model_info and model_info['history'] is not None:
            history = model_info['history']
            
            # 處理不同格式的 history
            if isinstance(history, dict):
                loss = history.get('loss', [])
                val_loss = history.get('val_loss', [])
            else:
                # 如果是 History 對象
                loss = history.history.get('loss', [])
                val_loss = history.history.get('val_loss', [])
            
            if loss and len(loss) > 0:
                ax1.plot(loss, label='Training Loss', linewidth=2, color='blue')
                ax1.plot(val_loss, label='Validation Loss', linewidth=2, color='orange')
                ax1.set_title(f'{model_type.upper()} Model Training Loss Curve', fontsize=12, fontweight='bold')
                ax1.set_xlabel('Epoch')
                ax1.set_ylabel('Loss (MSE)')
                ax1.legend()
                ax1.grid(True, alpha=0.3)
                
                # 標記最佳 epoch
                best_epoch = np.argmin(val_loss)
                ax1.scatter(best_epoch, val_loss[best_epoch], color='red', s=50, zorder=5, 
                           label=f'Best Model (Epoch {best_epoch})')
                ax1.legend()
            else:
                ax1.text(0.5, 0.5, 'Training history data not available', 
                        ha='center', va='center', transform=ax1.transAxes, fontsize=12)
                ax1.set_title(f'{model_type.upper()} Training Loss Curve', fontsize=12, fontweight='bold')
        else:
            ax1.text(0.5, 0.5, f'{model_type.upper()} does not have training loss curve\n(Tree-based models don\'t have iterative training)', 
                    ha='center', va='center', transform=ax1.transAxes, fontsize=10)
            ax1.set_title(f'{model_type.upper()} Training Info', fontsize=12, fontweight='bold')
        
        # 2. Full period actual vs predicted
        ax2 = axes[0, 1]
        all_dates = np.concatenate([train_dates, val_dates, test_dates])
        all_actual = np.concatenate([y_train_actual.flatten(), y_val_actual.flatten(), y_test_actual.flatten()])
        all_pred = np.concatenate([train_predict.flatten(), val_predict.flatten(), test_predict.flatten()])
        
        ax2.plot(all_dates, all_actual, label='Actual Price', color='blue', linewidth=1.5, alpha=0.7)
        ax2.plot(all_dates, all_pred, label=f'{model_type.upper()} Predicted Price', color='red', linewidth=1.5, alpha=0.7)
        ax2.axvline(x=train_dates[-1], color='green', linestyle='--', alpha=0.5, label='Train/Val Split')
        ax2.axvline(x=val_dates[-1], color='orange', linestyle='--', alpha=0.5, label='Val/Test Split')
        ax2.set_title(f'Full Period: Actual vs {model_type.upper()} Predicted', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Date')
        ax2.set_ylabel('Stock Price (HKD)')
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3)
        plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)
        
        # 3. Actual vs Predicted scatter plot
        ax3 = axes[0, 2]
        ax3.scatter(y_test_actual, test_predict, alpha=0.5, s=20, c='blue', edgecolors='black', linewidth=0.5)
        min_val = min(y_test_actual.min(), test_predict.min())
        max_val = max(y_test_actual.max(), test_predict.max())
        ax3.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
        ax3.fill_between([min_val, max_val], [min_val * 0.95, max_val * 0.95], 
                         [min_val * 1.05, max_val * 1.05], alpha=0.2, color='green', label='±5% Error Band')
        ax3.set_title(f'{model_type.upper()}: Actual vs Predicted Values', fontsize=12, fontweight='bold')
        ax3.set_xlabel('Actual Price (HKD)')
        ax3.set_ylabel('Predicted Price (HKD)')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Test set detailed comparison
        ax4 = axes[1, 0]
        ax4.plot(test_dates, y_test_actual, label='Actual Price', color='blue', linewidth=1.5)
        ax4.plot(test_dates, test_predict, label=f'{model_type.upper()} Predicted Price', color='red', linewidth=1.5)
        ax4.set_title(f'Test Set: {test_dates[0].strftime("%Y-%m-%d")} to {test_dates[-1].strftime("%Y-%m-%d")}', 
                      fontsize=11, fontweight='bold')
        ax4.set_xlabel('Date')
        ax4.set_ylabel('Price (HKD)')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        plt.setp(ax4.xaxis.get_majorticklabels(), rotation=45)
        
        # 5. Prediction error distribution
        ax5 = axes[1, 1]
        ax5.hist(errors.flatten(), bins=30, color='steelblue', edgecolor='black', alpha=0.7)
        ax5.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Error Line')
        ax5.axvline(x=np.mean(errors), color='green', linestyle='--', label=f'Mean Error: {np.mean(errors):.2f}')
        ax5.axvline(x=np.median(errors), color='orange', linestyle='--', label=f'Median Error: {np.median(errors):.2f}')
        ax5.set_title(f'{model_type.upper()} Test Set Prediction Error Distribution', fontsize=12, fontweight='bold')
        ax5.set_xlabel('Prediction Error (HKD)')
        ax5.set_ylabel('Frequency')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # 6. Accuracy at different tolerance levels
        ax6 = axes[1, 2]
        tolerance_levels = [1, 2, 3, 5, 10]
        accuracy_within_tolerance = []
        for tol in tolerance_levels:
            within_tolerance = np.mean(abs_pct_errors <= tol) * 100
            accuracy_within_tolerance.append(within_tolerance)
        
        bars = ax6.bar([f'{tol}%' for tol in tolerance_levels], accuracy_within_tolerance, 
                       color='steelblue', alpha=0.7)
        ax6.set_title(f'{model_type.upper()} Prediction Accuracy at Different Tolerance Levels', fontsize=12, fontweight='bold')
        ax6.set_xlabel('Error Tolerance')
        ax6.set_ylabel('Accuracy (%)')
        ax6.set_ylim(0, 100)
        ax6.grid(True, alpha=0.3, axis='y')
        for bar, val in zip(bars, accuracy_within_tolerance):
            height = bar.get_height()
            ax6.text(bar.get_x() + bar.get_width()/2., height, f'{val:.1f}%', ha='center', va='bottom')
        
        # 7. Future prediction (next 10 days)
        ax7 = axes[2, 0]
        last_data = df[available_features].values[-lookback:]
        last_data_scaled = model_info['scaler_X'].transform(last_data)
        
        if model_type == 'xgboost':
            last_data_flat = last_data_scaled.flatten().reshape(1, -1)
            future_predictions = []
            current_data = last_data_flat.copy()
            for _ in range(10):
                pred = model_info['model'].predict(current_data)[0]
                future_predictions.append(float(pred))
                current_data = np.roll(current_data, -1)
                current_data[0, -1] = pred
            future_predictions = np.array(future_predictions).reshape(-1, 1)
        else:
            current_sequence = last_data_scaled.reshape(1, lookback, -1)
            future_predictions = []
            for _ in range(10):
                pred = model_info['model'].predict(current_sequence, verbose=0)
                future_predictions.append(float(pred[0, 0]))
                new_point = current_sequence[0, -1, :].copy()
                current_sequence = np.roll(current_sequence, -1, axis=1)
                current_sequence[0, -1, :] = new_point
            future_predictions = np.array(future_predictions).reshape(-1, 1)
        
        future_predictions = model_info['scaler_y'].inverse_transform(future_predictions)
        
        # Generate future dates
        future_dates = []
        current_date = df.index[-1]
        for _ in range(10):
            current_date = current_date + timedelta(days=1)
            while current_date.weekday() >= 5:
                current_date = current_date + timedelta(days=1)
            future_dates.append(current_date)
        
        ax7.plot(df.index[-60:], df['Close'].values[-60:], label='Historical Price', color='blue', linewidth=2)
        ax7.plot(future_dates, future_predictions, label=f'{model_type.upper()} Predicted Price', color='red', linestyle='--', marker='o', linewidth=2, markersize=4)
        ax7.fill_between(future_dates, future_predictions.flatten() * 0.95, future_predictions.flatten() * 1.05, 
                         alpha=0.2, color='red', label='95% Confidence Interval')
        ax7.set_title(f'{model_type.upper()} Next 10 Days Price Prediction', fontsize=12, fontweight='bold')
        ax7.set_xlabel('Date')
        ax7.set_ylabel('Price (HKD)')
        ax7.legend()
        ax7.grid(True, alpha=0.3)
        plt.setp(ax7.xaxis.get_majorticklabels(), rotation=45)
        
        # 8. Direction prediction confusion matrix
        ax8 = axes[2, 1]
        cm = confusion_matrix(actual_direction[:min_len], pred_direction[:min_len], labels=[-1, 1])
        direction_labels = ['Down', 'Up']
        im = ax8.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        ax8.set_title(f'{model_type.upper()} Price Direction Prediction\nAccuracy: {direction_accuracy:.1f}%', 
                      fontsize=12, fontweight='bold')
        ax8.set_xlabel('Predicted Direction')
        ax8.set_ylabel('Actual Direction')
        ax8.set_xticks([0, 1])
        ax8.set_yticks([0, 1])
        ax8.set_xticklabels(direction_labels)
        ax8.set_yticklabels(direction_labels)
        
        for i in range(2):
            for j in range(2):
                text = ax8.text(j, i, cm[i, j], ha="center", va="center",
                              color="white" if cm[i, j] > cm.max() / 2 else "black")
        plt.colorbar(im, ax=ax8)
        
        # 9. HSI correlation analysis
        ax9 = axes[2, 2]
        if 'Stock_HSI_Correlation' in df.columns:
            hsi_corr = df['Stock_HSI_Correlation'].dropna()
            ax9.plot(hsi_corr.index, hsi_corr.values, color='purple', linewidth=1.5)
            ax9.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
            ax9.fill_between(hsi_corr.index, 0, hsi_corr.values, 
                            where=(hsi_corr.values > 0), color='green', alpha=0.3, label='Positive Correlation')
            ax9.fill_between(hsi_corr.index, 0, hsi_corr.values, 
                            where=(hsi_corr.values < 0), color='red', alpha=0.3, label='Negative Correlation')
            ax9.set_title('Rolling Correlation with Hang Seng Index (20-day)', fontsize=12, fontweight='bold')
            ax9.set_xlabel('Date')
            ax9.set_ylabel('Correlation Coefficient')
            ax9.legend()
            ax9.grid(True, alpha=0.3)
            plt.setp(ax9.xaxis.get_majorticklabels(), rotation=45)
            
            avg_corr = hsi_corr.mean()
            ax9.text(0.02, 0.98, f'Average Correlation: {avg_corr:.3f}', 
                    transform=ax9.transAxes, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        else:
            ax9.text(0.5, 0.5, 'HSI data not available\nPlease download HSI data first', 
                    ha='center', va='center', transform=ax9.transAxes)
            ax9.set_title('HSI Correlation Analysis', fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(plot_path, dpi=100, bbox_inches='tight')
        plt.close()
        
        return FileResponse(plot_path, media_type="image/png", filename=f"{request.stock_code}_{model_type}_analysis.png")
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"Analysis error: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))   

@app.get("/api/comparison_report/{model_type}")
async def get_comparison_report(model_type: str):
    """Generate comparison report for a specific model type"""
    try:
        # Load all trained models of specified type
        all_results = []
        sector_performance = {}
        
        # Get all stock files
        stock_files = [f.replace('.csv', '') for f in os.listdir(DATA_PATH) if f.endswith('.csv')]
        
        for stock_code in stock_files:
            model_key = f"{stock_code}_{model_type}"
            
            if model_key not in trained_models:
                model_info = load_trained_model(stock_code, model_type)
                if model_info is None:
                    continue
                
                file_path = f"{DATA_PATH}/{stock_code}.csv"
                if os.path.exists(file_path):
                    df = pd.read_csv(file_path, index_col=0, parse_dates=True)
                    if hsi_data is None:
                        load_hsi_data()
                    df = add_technical_indicators(df, hsi_data)
                    
                    trained_models[model_key] = {
                        'model': model_info['model'],
                        'scaler_X': model_info['scaler_X'],
                        'scaler_y': model_info['scaler_y'],
                        'df': df,
                        'available_features': model_info['available_features'],
                        'lookback': model_info['lookback'],
                        'model_type': model_type,
                        'stock_code': stock_code,
                        'metrics': {}
                    }
            
            if model_key in trained_models:
                model_info = trained_models[model_key]
                df = model_info['df']
                lookback = model_info.get('lookback', 20)
                available_features = model_info['available_features']
                sector = get_stock_sector(stock_code)
                
                # Prepare data for evaluation
                X_data = model_info['scaler_X'].transform(df[available_features])
                y_data = model_info['scaler_y'].transform(df[['Close']])
                
                X, y = create_sequences(X_data, y_data, lookback)
                
                n = len(X)
                train_size = int(n * 0.7)
                val_size = int(n * 0.15)
                X_test = X[train_size+val_size:]
                y_test = y[train_size+val_size:]
                
                if len(X_test) == 0:
                    continue
                
                # Predict based on model type
                if model_type == 'xgboost':
                    X_test_2d = X_test.reshape(X_test.shape[0], X_test.shape[1] * X_test.shape[2])
                    predictions = model_info['model'].predict(X_test_2d).reshape(-1, 1)
                else:
                    predictions = model_info['model'].predict(X_test, verbose=0)
                
                predictions = model_info['scaler_y'].inverse_transform(predictions)
                y_test_actual = model_info['scaler_y'].inverse_transform(y_test)
                
                mae = float(mean_absolute_error(y_test_actual, predictions))
                rmse = float(np.sqrt(mean_squared_error(y_test_actual, predictions)))
                r2 = float(r2_score(y_test_actual, predictions))
                r2_display = max(-1.0, min(1.0, r2))
                
                # Future prediction
                last_data = df[available_features].values[-lookback:]
                last_data_scaled = model_info['scaler_X'].transform(last_data)
                
                if model_type == 'xgboost':
                    last_data_flat = last_data_scaled.flatten().reshape(1, -1)
                    future_predictions = []
                    current_data = last_data_flat.copy()
                    for _ in range(5):
                        pred = model_info['model'].predict(current_data)[0]
                        future_predictions.append(float(pred))
                        current_data = np.roll(current_data, -1)
                        current_data[0, -1] = pred
                    future_predictions = np.array(future_predictions).reshape(-1, 1)
                else:
                    current_sequence = last_data_scaled.reshape(1, lookback, -1)
                    future_predictions = []
                    for _ in range(5):
                        pred = model_info['model'].predict(current_sequence, verbose=0)
                        future_predictions.append(float(pred[0, 0]))
                        new_point = current_sequence[0, -1, :].copy()
                        current_sequence = np.roll(current_sequence, -1, axis=1)
                        current_sequence[0, -1, :] = new_point
                    future_predictions = np.array(future_predictions).reshape(-1, 1)
                
                future_predictions = model_info['scaler_y'].inverse_transform(future_predictions)
                future_predictions_flat = [float(x) for x in future_predictions.flatten()]
                future_trend = "Up" if future_predictions_flat[-1] > future_predictions_flat[0] else "Down"
                future_change = float(((future_predictions_flat[-1] / future_predictions_flat[0] - 1) * 100))
                
                result = {
                    'stock_code': str(stock_code),
                    'stock_name': STOCK_NAMES.get(stock_code, str(stock_code)),
                    'sector': str(sector),
                    'mae': mae,
                    'rmse': rmse,
                    'r2': r2_display,
                    'r2_actual': r2,
                    'future_trend': future_trend,
                    'future_change': future_change
                }
                all_results.append(result)
                
                # Aggregate sector performance
                if sector not in sector_performance:
                    sector_performance[sector] = {'mae': [], 'r2': [], 'stocks': []}
                
                if r2 > -10:
                    sector_performance[sector]['mae'].append(mae)
                    sector_performance[sector]['r2'].append(r2_display)
                sector_performance[sector]['stocks'].append(stock_code)
        
        if not all_results:
            raise HTTPException(status_code=404, detail=f"No trained models found for {model_type}")
        
        # 在這裡定義 sector_avg - 修正點
        sector_avg = []
        for sector, data in sector_performance.items():
            if data['r2']:
                avg_r2 = float(np.mean(data['r2']))
                avg_mae = float(np.mean(data['mae'])) if data['mae'] else 0
            else:
                avg_r2 = 0
                avg_mae = 0
            
            sector_avg.append({
                'sector': str(sector),
                'avg_mae': avg_mae,
                'avg_r2': avg_r2,
                'num_stocks': int(len(data['stocks']))
            })
        sector_avg.sort(key=lambda x: x['avg_r2'], reverse=True)
        
        # Sort results by R²
        all_results.sort(key=lambda x: x['r2_actual'], reverse=True)
        
        # Generate comparison plot
        plot_path = f"{REPORTS_PATH}/comparison_{model_type}.png"
        
        # Ensure directory exists
        Path(REPORTS_PATH).mkdir(parents=True, exist_ok=True)
        
        fig = plt.figure(figsize=(20, 14))
        
        # Define sector colors
        sector_colors = {
            'Technology': '#FF6B6B',
            'Financial': '#4ECDC4',
            'Consumer': '#45B7D1',
            'Other': '#96CEB4'
        }
        
        # 1. MAE comparison by stock
        ax1 = plt.subplot(2, 3, 1)
        stocks = [r['stock_code'] for r in all_results]
        mae_values = [r['mae'] for r in all_results]
        colors = [sector_colors.get(r['sector'], '#96CEB4') for r in all_results]
        bars1 = ax1.bar(stocks, mae_values, color=colors)
        ax1.set_title(f'{model_type.upper()} - Mean Absolute Error (MAE) by Stock\n(Lower is Better)', fontsize=12, fontweight='bold')
        ax1.set_ylabel('MAE (HKD)')
        ax1.set_xlabel('Stock Code')
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')
        ax1.grid(True, alpha=0.3, axis='y')
        
        for bar, val in zip(bars1, mae_values):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height, f'{val:.2f}', 
                    ha='center', va='bottom', fontsize=8)
        
        # 2. R² comparison by stock
        ax2 = plt.subplot(2, 3, 2)
        r2_values = [r['r2'] for r in all_results]
        bars2 = ax2.bar(stocks, r2_values, color=colors)
        ax2.axhline(y=0.8, color='green', linestyle='--', label='Excellent (0.8)', alpha=0.5, linewidth=1)
        ax2.axhline(y=0.5, color='orange', linestyle='--', label='Good (0.5)', alpha=0.5, linewidth=1)
        ax2.axhline(y=0, color='red', linestyle='--', label='Baseline (0)', alpha=0.5, linewidth=1)
        
        min_r2 = min(r2_values)
        max_r2 = max(r2_values)
        if min_r2 < -1:
            ax2.set_ylim(-1, max(1, max_r2 + 0.1))
        else:
            ax2.set_ylim(min(min_r2 - 0.1, -0.5), max(1, max_r2 + 0.1))
        
        ax2.set_title(f'{model_type.upper()} - R² Score by Stock\n(Higher is Better)', fontsize=12, fontweight='bold')
        ax2.set_ylabel('R² Score')
        ax2.set_xlabel('Stock Code')
        ax2.legend(fontsize=8, loc='lower right')
        plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')
        ax2.grid(True, alpha=0.3, axis='y')
        
        for bar, val in zip(bars2, r2_values):
            height = bar.get_height()
            val_display = f'{val:.3f}'
            va = 'bottom' if height > -0.5 else 'top'
            ax2.text(bar.get_x() + bar.get_width()/2., height, val_display, 
                    ha='center', va=va, fontsize=8)
        
        # 3. Sector Performance Comparison - MAE
        ax3 = plt.subplot(2, 3, 3)
        if sector_avg:  # 確保 sector_avg 有數據
            sectors = [s['sector'] for s in sector_avg]
            sector_mae = [s['avg_mae'] for s in sector_avg]
            sector_colors_list = [sector_colors.get(s, '#96CEB4') for s in sectors]
            bars3 = ax3.bar(sectors, sector_mae, color=sector_colors_list)
            ax3.set_title(f'{model_type.upper()} - Sector Average MAE Comparison\n(Lower is Better)', fontsize=12, fontweight='bold')
            ax3.set_ylabel('Average MAE (HKD)')
            ax3.set_xlabel('Sector')
            ax3.grid(True, alpha=0.3, axis='y')
            
            for bar, val in zip(bars3, sector_mae):
                height = bar.get_height()
                ax3.text(bar.get_x() + bar.get_width()/2., height, f'{val:.2f}', 
                        ha='center', va='bottom', fontsize=10)
        else:
            ax3.text(0.5, 0.5, 'No sector data available', ha='center', va='center')
            ax3.set_title(f'{model_type.upper()} - Sector Average MAE Comparison', fontsize=12, fontweight='bold')
        
        # 4. Sector Performance Comparison - R²
        ax4 = plt.subplot(2, 3, 4)
        if sector_avg:  # 確保 sector_avg 有數據
            sector_r2 = [s['avg_r2'] for s in sector_avg]
            bars4 = ax4.bar(sectors, sector_r2, color=sector_colors_list)
            ax4.axhline(y=0.8, color='green', linestyle='--', label='Excellent', alpha=0.5, linewidth=1)
            ax4.axhline(y=0.5, color='orange', linestyle='--', label='Good', alpha=0.5, linewidth=1)
            ax4.axhline(y=0, color='red', linestyle='--', label='Baseline', alpha=0.5, linewidth=1)
            ax4.set_title(f'{model_type.upper()} - Sector Average R² Score Comparison\n(Higher is Better)', fontsize=12, fontweight='bold')
            ax4.set_ylabel('Average R² Score')
            ax4.set_xlabel('Sector')
            ax4.legend(fontsize=8)
            ax4.grid(True, alpha=0.3, axis='y')
            
            for bar, val in zip(bars4, sector_r2):
                height = bar.get_height()
                ax4.text(bar.get_x() + bar.get_width()/2., height, f'{val:.3f}', 
                        ha='center', va='bottom' if height > -0.3 else 'top', fontsize=10)
        else:
            ax4.text(0.5, 0.5, 'No sector data available', ha='center', va='center')
            ax4.set_title(f'{model_type.upper()} - Sector Average R² Score Comparison', fontsize=12, fontweight='bold')
        
        # 5. Future prediction trend by stock
        ax5 = plt.subplot(2, 3, 5)
        future_changes = [r['future_change'] for r in all_results]
        trend_colors = ['green' if r['future_trend'] == 'Up' else 'red' for r in all_results]
        bars5 = ax5.bar(stocks, future_changes, color=trend_colors)
        ax5.axhline(y=0, color='black', linestyle='-', linewidth=1)
        ax5.set_title(f'{model_type.upper()} - Next 5 Days Predicted Change (%)\n(Green=Up, Red=Down)', fontsize=12, fontweight='bold')
        ax5.set_ylabel('Change Percentage (%)')
        ax5.set_xlabel('Stock Code')
        plt.setp(ax5.xaxis.get_majorticklabels(), rotation=45, ha='right')
        ax5.grid(True, alpha=0.3, axis='y')
        
        for bar, val in zip(bars5, future_changes):
            height = bar.get_height()
            va = 'bottom' if height > 0 else 'top'
            ax5.text(bar.get_x() + bar.get_width()/2., height, f'{val:.1f}%', 
                    ha='center', va=va, fontsize=8)
        
        # 6. Comprehensive performance score
        ax6 = plt.subplot(2, 3, 6)
        mae_array = np.array([float(x) for x in mae_values])
        r2_array = np.array([float(x) for x in r2_values])
        
        if np.max(mae_array) > 0:
            norm_mae = 1 - (mae_array / np.max(mae_array))
        else:
            norm_mae = np.zeros_like(mae_array)
        
        norm_r2 = np.clip((r2_array + 1) / 2, 0, 1)
        norm_r2 = np.where(r2_array < 0, norm_r2 * 0.3, norm_r2)
        
        combined_score = (norm_mae * 0.4 + norm_r2 * 0.6) * 100
        combined_score = np.clip(combined_score, 0, 100)
        combined_score = [float(x) for x in combined_score]
        
        bars6 = ax6.bar(stocks, combined_score, color=colors)
        ax6.set_title(f'{model_type.upper()} - Comprehensive Performance Score (0-100)\n(Higher is Better)', fontsize=12, fontweight='bold')
        ax6.set_ylabel('Score')
        ax6.set_xlabel('Stock Code')
        plt.setp(ax6.xaxis.get_majorticklabels(), rotation=45, ha='right')
        ax6.grid(True, alpha=0.3, axis='y')
        ax6.set_ylim(0, 105)
        
        for bar, val in zip(bars6, combined_score):
            height = bar.get_height()
            ax6.text(bar.get_x() + bar.get_width()/2., height, f'{val:.1f}', 
                    ha='center', va='bottom', fontsize=8)
        
        plt.suptitle(f'{model_type.upper()} Model Performance Comparison Report', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(plot_path, dpi=120, bbox_inches='tight')
        plt.close()
        
        return FileResponse(plot_path, media_type="image/png", filename=f"comparison_{model_type}.png")
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"Comparison report error: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))  

@app.get("/api/model_status/{stock_code}")
async def get_model_status(stock_code: str):
    """Get training status for all model types with data info"""
    status = {}
    
    for model_type in ['lstm', 'gru', 'xgboost']:
        if model_type == 'xgboost':
            model_path = f"{MODELS_PATH}/{stock_code}_xgboost.pkl"
            scaler_path = f"{MODELS_PATH}/{stock_code}_xgboost_scalers.pkl"
        else:
            model_path = f"{MODELS_PATH}/{stock_code}_{model_type}.keras"
            scaler_path = f"{MODELS_PATH}/{stock_code}_{model_type}_scalers.pkl"
        
        if os.path.exists(model_path) and os.path.exists(scaler_path):
            # 加載訓練信息
            try:
                with open(scaler_path, 'rb') as f:
                    scalers = pickle.load(f)
                    training_info = scalers.get('training_info', {})
                
                # 獲取當前數據的信息
                current_data_path = f"{DATA_PATH}/{stock_code}.csv"
                if os.path.exists(current_data_path):
                    df = pd.read_csv(current_data_path, index_col=0, parse_dates=True)
                    current_data_to = df.index[-1].strftime("%Y-%m-%d")
                    trained_data_to = training_info.get('data_date_to', 'Unknown')
                    
                    # 檢查數據是否匹配
                    is_data_match = (current_data_to == trained_data_to)
                else:
                    is_data_match = False
                
                status[model_type] = {
                    "status": "trained",
                    "trained_at": training_info.get('trained_at', 'Unknown'),
                    "data_date_from": training_info.get('data_date_from', 'Unknown'),
                    "data_date_to": training_info.get('data_date_to', 'Unknown'),
                    "data_records": training_info.get('data_records', 0),
                    "metrics": training_info.get('metrics', {}),
                    "is_up_to_date": is_data_match
                }
            except:
                status[model_type] = {
                    "status": "trained",
                    "is_up_to_date": False,
                    "note": "Training info not available"
                }
        else:
            status[model_type] = {
                "status": "not_trained",
                "is_up_to_date": False
            }
    
    return {"status": status}
   
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)