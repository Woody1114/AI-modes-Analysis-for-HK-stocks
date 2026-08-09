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
  const [modelStatusMap, setModelStatusMap] = useState<{[key: string]: any}>({});
  
  useEffect(() => {
    fetchAvailableStocks();
  }, []);
  
  useEffect(() => {
    if (selectedStock) {
      fetchModelStatus();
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
  
  const fetchModelStatus = async () => {
    try {
      const response = await axios.get(`${API_BASE_URL}/api/model_status/${selectedStock}`);
      // API 返回的是 { status: { lstm: {...}, gru: {...}, xgboost: {...} } }
      setModelStatusMap(response.data.status);
    } catch (error) {
      console.error('Failed to fetch model status:', error);
      setModelStatusMap({});
    }
  };
  
  // 檢查特定模型是否已訓練且數據是最新的
  const isModelReady = (modelType: string): boolean => {
    const modelStatus = modelStatusMap[modelType];
    if (!modelStatus) return false;
    
    // 檢查狀態是否為 'trained' 並且數據是最新的
    return modelStatus.status === 'trained' && modelStatus.is_up_to_date === true;
  };
  
  // 獲取模型狀態的詳細信息
  const getModelStatusInfo = (modelType: string) => {
    const modelStatus = modelStatusMap[modelType];
    if (!modelStatus) return { isTrained: false, isUpToDate: false, message: 'Not trained' };
    
    if (modelStatus.status !== 'trained') {
      return { isTrained: false, isUpToDate: false, message: 'Not trained' };
    }
    
    if (modelStatus.is_up_to_date) {
      return { 
        isTrained: true, 
        isUpToDate: true, 
        message: `Trained (R²: ${modelStatus.metrics?.r2?.toFixed(4) || 'N/A'})` 
      };
    } else {
      return { 
        isTrained: true, 
        isUpToDate: false, 
        message: `Outdated - Trained on ${modelStatus.data_date_to}` 
      };
    }
  };
  
  const handleModelAnalysis = async () => {
    // 再次檢查模型是否準備好
    if (!isModelReady(selectedModelType)) {
      const info = getModelStatusInfo(selectedModelType);
      setError(`${selectedModelType.toUpperCase()} model is not ready. ${info.message}. Please retrain the model with latest data.`);
      return;
    }
    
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
  
  // 渲染模型狀態指示器
  const renderModelStatusIndicator = (modelType: string) => {
    const modelStatus = modelStatusMap[modelType];
    
    if (!modelStatus || modelStatus.status !== 'trained') {
      return (
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <span style={{
            display: 'inline-block',
            width: '10px',
            height: '10px',
            borderRadius: '50%',
            backgroundColor: '#dc3545'
          }}></span>
          <span style={{ fontSize: '0.85rem', color: '#dc3545' }}>Not Trained</span>
        </div>
      );
    }
    
    if (modelStatus.is_up_to_date) {
      return (
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <span style={{
            display: 'inline-block',
            width: '10px',
            height: '10px',
            borderRadius: '50%',
            backgroundColor: '#28a745'
          }}></span>
          <span style={{ fontSize: '0.85rem', color: '#28a745' }}>
            ✓ Up to Date (R²: {modelStatus.metrics?.r2?.toFixed(4) || 'N/A'})
          </span>
        </div>
      );
    } else {
      return (
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <span style={{
            display: 'inline-block',
            width: '10px',
            height: '10px',
            borderRadius: '50%',
            backgroundColor: '#ffc107'
          }}></span>
          <span style={{ fontSize: '0.85rem', color: '#856404' }}>
            ⚠ Outdated (Trained: {modelStatus.data_date_to})
          </span>
        </div>
      );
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
        
        {/* 顯示所選模型的狀態 */}
        <div style={{ 
          marginTop: '1rem', 
          marginBottom: '1rem', 
          padding: '1rem', 
          backgroundColor: '#f8f9fa', 
          borderRadius: '5px',
          borderLeft: `4px solid ${
            !modelStatusMap[selectedModelType] || modelStatusMap[selectedModelType]?.status !== 'trained' ? '#dc3545' :
            modelStatusMap[selectedModelType]?.is_up_to_date ? '#28a745' : '#ffc107'
          }`
        }}>
          <div style={{ fontWeight: 'bold', marginBottom: '8px' }}>
            {selectedModelType.toUpperCase()} Model Status:
          </div>
          {renderModelStatusIndicator(selectedModelType)}
          {modelStatusMap[selectedModelType]?.status === 'trained' && !modelStatusMap[selectedModelType]?.is_up_to_date && (
            <div style={{ fontSize: '0.8rem', color: '#856404', marginTop: '8px' }}>
              💡 Tip: Please retrain the model in "Data Management" page with the latest data for accurate predictions.
            </div>
          )}
          {(!modelStatusMap[selectedModelType] || modelStatusMap[selectedModelType]?.status !== 'trained') && (
            <div style={{ fontSize: '0.8rem', color: '#dc3545', marginTop: '8px' }}>
              💡 Tip: Please train the model in "Data Management" page first.
            </div>
          )}
        </div>
        
        <div className="button-group">
          <button 
            className="btn btn-info" 
            onClick={handleModelAnalysis}
            disabled={loadingModel || !isModelReady(selectedModelType)}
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
          <div className="status-message status-error" style={{ marginTop: '1rem' }}>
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