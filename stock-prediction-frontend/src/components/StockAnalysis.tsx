import React, { useState, useEffect } from 'react';
import axios from 'axios';

const API_BASE_URL = 'http://localhost:8000';

const StockAnalysis: React.FC = () => {
  const [availableStocks, setAvailableStocks] = useState<any[]>([]);
  const [selectedStock, setSelectedStock] = useState<string>('0700.HK');
  const [lstmImage, setLstmImage] = useState<string>('');
  const [basicImage, setBasicImage] = useState<string>('');
  const [loadingLSTM, setLoadingLSTM] = useState<boolean>(false);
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
      setModelStatus(response.data);
    } catch (error) {
      console.error('Failed to check model status:', error);
    }
  };
  
  const handleLSTMAnalysis = async () => {
    setLoadingLSTM(true);
    setError('');
    setLstmImage('');
    
    try {
      const response = await axios.get(`${API_BASE_URL}/api/analyze/${selectedStock}`, {
        responseType: 'blob'
      });
      
      const imageUrl = URL.createObjectURL(response.data);
      setLstmImage(imageUrl);
    } catch (error: any) {
      if (error.response?.status === 404) {
        setError('Model not found. Please train the model first.');
      } else {
        setError(`LSTM Analysis failed: ${error.response?.data?.detail || error.message}`);
      }
    } finally {
      setLoadingLSTM(false);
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
        <h3>Select Stock for Analysis</h3>
        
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
        
        {modelStatus && (
          <div className={`status-message ${modelStatus.status === 'trained' ? 'status-success' : 'status-info'}`}>
            {modelStatus.status === 'trained' ? 
              `✅ Model is trained. ${modelStatus.metrics.r2 ? `R²: ${modelStatus.metrics.r2.toFixed(4)}` : ''}` : 
              '⚠️ Model not trained yet. Please train the model in Data Management page.'}
          </div>
        )}
        
        <div className="button-group">
          <button 
            className="btn btn-info" 
            onClick={handleLSTMAnalysis}
            disabled={loadingLSTM || modelStatus?.status !== 'trained'}
          >
            {loadingLSTM ? 'Generating...' : '📊 Generate LSTM Analysis'}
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
      
      {lstmImage && (
        <div className="card">
          <h3>LSTM Comprehensive Analysis Report - {selectedStock}</h3>
          <img src={lstmImage} alt="LSTM Analysis" className="analysis-image" />
          <div className="button-group" style={{ marginTop: '1rem' }}>
            <a 
              href={lstmImage} 
              download={`${selectedStock}_LSTM.png`}
              className="btn btn-primary"
            >
              Download LSTM Report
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