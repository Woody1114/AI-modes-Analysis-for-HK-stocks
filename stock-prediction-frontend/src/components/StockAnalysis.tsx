import React, { useState, useEffect } from 'react';
import axios from 'axios';

const API_BASE_URL = 'http://localhost:8000';

const StockAnalysis: React.FC = () => {
  const [availableStocks, setAvailableStocks] = useState<any[]>([]);
  const [selectedStock, setSelectedStock] = useState<string>('0700.HK');
  const [selectedModelType, setSelectedModelType] = useState<string>('lstm');
  const [modelImage, setModelImage] = useState<string>('');
  const [basicImage, setBasicImage] = useState<string>('');
  const [loadingModel, setLoadingModel] = useState<boolean>(false);
  const [loadingBasic, setLoadingBasic] = useState<boolean>(false);
  const [error, setError] = useState<string>('');
  const [modelStatus, setModelStatus] = useState<any>(null);
  
  useEffect(() => {
    fetchAvailableStocks();
  }, []);
  
  useEffect(() => {
    if (selectedStock) {
      checkModelStatus();
    }
  }, [selectedStock]);
  
  const fetchAvailableStocks = async () => {
    try {
      const response = await axios.get(`${API_BASE_URL}/api/stocks`);
      setAvailableStocks(response.data.stocks);
      if (response.data.stocks.length > 0) {
        setSelectedStock(response.data.stocks[0].code);
      }
    } catch (error) {
      console.error('Failed to fetch stocks:', error);
    }
  };
  
  const checkModelStatus = async () => {
    try {
      const response = await axios.get(`${API_BASE_URL}/api/model_status/${selectedStock}`);
      setModelStatus(response.data.status);
    } catch (error) {
      console.error('Failed to check model status:', error);
    }
  };
  
  const handleModelAnalysis = async () => {
    setLoadingModel(true);
    setError('');
    setModelImage('');
    
    try {
      const response = await axios.post(`${API_BASE_URL}/api/analyze`, {
        stock_code: selectedStock,
        model_type: selectedModelType
      }, {
        responseType: 'blob'
      });
      
      const imageUrl = URL.createObjectURL(response.data);
      setModelImage(imageUrl);
    } catch (error: any) {
      if (error.response?.status === 404) {
        setError(`${selectedModelType.toUpperCase()} model not found. Please train the model first.`);
      } else {
        setError(`Analysis failed: ${error.response?.data?.detail || error.message}`);
      }
    } finally {
      setLoadingModel(false);
    }
  };
  
  
  const handleBasicVisualization = async () => {
    setLoadingBasic(true);
    setError('');
    setBasicImage('');
    
    try {
      const response = await axios.get(`${API_BASE_URL}/api/basic_visualization/${selectedStock}`, {
        responseType: 'blob'
      });
      
      const imageUrl = URL.createObjectURL(response.data);
      setBasicImage(imageUrl);
    } catch (error: any) {
      setError(`Basic visualization failed: ${error.response?.data?.detail || error.message}`);
    } finally {
      setLoadingBasic(false);
    }
  };
  
return (
    <div>
      <h2>Stock Analysis</h2>
      
      <div className="card">
        <h3>Select Stock and Model for Analysis</h3>
        
        <div className="form-group">
          <label>Stock Code:</label>
          <select 
            value={selectedStock} 
            onChange={(e) => setSelectedStock(e.target.value)}
          >
            {availableStocks.map((stock: any) => (
              <option key={stock.code} value={stock.code}>
                {stock.code} - {stock.name} ({stock.sector})
              </option>
            ))}
          </select>
        </div>
        
        <div className="form-group">
          <label>Model Type:</label>
          <select 
            value={selectedModelType} 
            onChange={(e) => setSelectedModelType(e.target.value)}
          >
            <option value="lstm">LSTM (Long Short-Term Memory)</option>
            <option value="gru">GRU (Gated Recurrent Unit)</option>
            <option value="xgboost">XGBoost</option>
          </select>
        </div>
        
        {modelStatus && (
          <div className={`status-message ${modelStatus[selectedModelType] === 'trained' ? 'status-success' : 'status-info'}`}>
            {modelStatus[selectedModelType] === 'trained' ? 
              `✅ ${selectedModelType.toUpperCase()} model is trained` : 
              `⚠️ ${selectedModelType.toUpperCase()} model not trained yet. Please train the model in Data Management page.`}
          </div>
        )}
        
        <div className="button-group">
          <button 
            className="btn btn-info" 
            onClick={handleModelAnalysis}
            disabled={loadingModel || modelStatus?.[selectedModelType] !== 'trained'}
          >
            {loadingModel ? 'Generating...' : `📊 Generate ${selectedModelType.toUpperCase()} Analysis`}
          </button>
          
          <button 
            className="btn btn-primary" 
            onClick={handleBasicVisualization}
            disabled={loadingBasic}
          >
            {loadingBasic ? 'Generating...' : '📈 Generate Basic EDA'}
          </button>
        </div>
        
        {error && (
          <div className="status-message status-error">
            {error}
          </div>
        )}
      </div>
      
      {modelImage && (
        <div className="card">
          <h3>{selectedModelType.toUpperCase()} Comprehensive Analysis Report - {selectedStock}</h3>
          <img src={modelImage} alt="Model Analysis" className="analysis-image" />
          <div className="button-group" style={{ marginTop: '1rem' }}>
            <a 
              href={modelImage} 
              download={`${selectedStock}_${selectedModelType}_analysis.png`}
              className="btn btn-primary"
            >
              Download Report
            </a>
          </div>
        </div>
      )}
      
      {basicImage && (
        <div className="card">
          <h3>Basic Exploratory Data Analysis - {selectedStock}</h3>
          <img src={basicImage} alt="Basic Analysis" className="analysis-image" />
          <div className="button-group" style={{ marginTop: '1rem' }}>
            <a 
              href={basicImage} 
              download={`${selectedStock}_basic.png`}
              className="btn btn-primary"
            >
              Download Basic Report
            </a>
          </div>
        </div>
      )}
    </div>
  );
};

export default StockAnalysis;