import React, { useState, useEffect } from 'react';
import axios from 'axios';

const API_BASE_URL = 'http://localhost:8000';

const DataManagement: React.FC = () => {
  const [stockCodes, setStockCodes] = useState<string>('0700.HK,9988.HK,1810.HK,0005.HK,0939.HK,3988.HK,1929.HK,2020.HK,0688.HK');
  const [dateFrom, setDateFrom] = useState<string>('');
  const [dateTo, setDateTo] = useState<string>('');
  const [downloadStatus, setDownloadStatus] = useState<string>('');
  const [downloadLoading, setDownloadLoading] = useState<boolean>(false);
  const [hsiLoading, setHsiLoading] = useState<boolean>(false);
  
  const [trainStockCode, setTrainStockCode] = useState<string>('0700.HK');
  const [selectedModelType, setSelectedModelType] = useState<string>('lstm');
  const [epochs, setEpochs] = useState<number>(30);
  const [lookback, setLookback] = useState<number>(20);
  const [trainStatus, setTrainStatus] = useState<string>('');
  const [trainLoading, setTrainLoading] = useState<boolean>(false);
  const [trainAllLoading, setTrainAllLoading] = useState<boolean>(false);
  const [trainProgress, setTrainProgress] = useState<{current: number; total: number; currentStock: string; currentModel: string}>({
    current: 0, total: 0, currentStock: '', currentModel: ''
  });
  const [availableStocks, setAvailableStocks] = useState<any[]>([]);
  const [modelStatusMap, setModelStatusMap] = useState<{[key: string]: any}>({});
  
  // Sector mapping
  const [sectorMapping, setSectorMapping] = useState<any>({
    "Technology": ["0700.HK", "9988.HK", "1810.HK"],
    "Financial": ["0005.HK", "0939.HK", "3988.HK"],
    "Consumer": ["1929.HK", "2020.HK", "0688.HK"]
  });
  const [savingMapping, setSavingMapping] = useState<boolean>(false);
  
  useEffect(() => {
    fetchAvailableStocks();
    fetchSectorMapping();
  }, []);
  
  // 當 availableStocks 改變時，獲取所有股票的模型狀態
  useEffect(() => {
    if (availableStocks.length > 0) {
      fetchAllModelStatus();
    }
  }, [availableStocks]);
  
  const fetchAvailableStocks = async () => {
    try {
      const response = await axios.get(`${API_BASE_URL}/api/stocks`);
      setAvailableStocks(response.data.stocks);
    } catch (error) {
      console.error('Failed to fetch stocks:', error);
    }
  };
  
  const fetchSectorMapping = async () => {
    try {
      const response = await axios.get(`${API_BASE_URL}/api/sector_mapping`);
      setSectorMapping(response.data.sector_mapping);
    } catch (error) {
      console.error('Failed to fetch sector mapping:', error);
    }
  };
  
  // 獲取所有股票的模型狀態
  const fetchAllModelStatus = async () => {
    const statusMap: {[key: string]: any} = {};
    for (const stock of availableStocks) {
      try {
        const response = await axios.get(`${API_BASE_URL}/api/model_status/${stock.code}`);
        // 修正：API 返回的是 { status: {...} }，所以需要取 response.data.status
        statusMap[stock.code] = response.data.status;
      } catch (error) {
        console.error(`Failed to fetch status for ${stock.code}:`, error);
        statusMap[stock.code] = {
          lstm: 'not_trained',
          gru: 'not_trained',
          xgboost: 'not_trained'
        };
      }
    }
    setModelStatusMap(statusMap);
  };
  
  // 獲取單一股票的模型狀態（訓練後更新）
  const fetchSingleModelStatus = async (stockCode: string) => {
    try {
      const response = await axios.get(`${API_BASE_URL}/api/model_status/${stockCode}`);
      setModelStatusMap(prev => ({
        ...prev,
        [stockCode]: response.data.status  // 修正：取 response.data.status
      }));
    } catch (error) {
      console.error(`Failed to fetch status for ${stockCode}:`, error);
    }
  };
  
  const handleDownloadHSI = async () => {
    setHsiLoading(true);
    setDownloadStatus('');
    
    try {
      const response = await axios.post(`${API_BASE_URL}/api/download_hsi`, {
        stock_codes: ["^HSI"],
        date_from: dateFrom || null,
        date_to: dateTo || null
      });
      
      if (response.data.status === 'success') {
        setDownloadStatus(`✅ HSI data downloaded successfully! Records: ${response.data.records}`);
        await fetchAvailableStocks();
      } else {
        setDownloadStatus(`❌ HSI download failed: ${response.data.message}`);
      }
    } catch (error: any) {
      setDownloadStatus(`❌ HSI download failed: ${error.response?.data?.detail || error.message}`);
    } finally {
      setHsiLoading(false);
    }
  };
  
  const handleDownloadStocks = async () => {
    setDownloadLoading(true);
    setDownloadStatus('');
    
    const stockArray = stockCodes.split(',').map(s => s.trim());
    
    try {
      const response = await axios.post(`${API_BASE_URL}/api/download`, {
        stock_codes: stockArray,
        date_from: dateFrom || null,
        date_to: dateTo || null
      });
      
      if (response.data.status === 'success') {
        setDownloadStatus(`✅ Download successful! Downloaded: ${response.data.downloaded.join(', ')}. Failed: ${response.data.failed.join(', ')}`);
        await fetchAvailableStocks();
      }
    } catch (error: any) {
      setDownloadStatus(`❌ Download failed: ${error.response?.data?.detail || error.message}`);
    } finally {
      setDownloadLoading(false);
    }
  };
  
  const handleSaveSectorMapping = async () => {
    setSavingMapping(true);
    try {
      await axios.post(`${API_BASE_URL}/api/sector_mapping`, {
        sector_mapping: sectorMapping
      });
      setDownloadStatus('✅ Sector mapping saved successfully!');
      await fetchAvailableStocks();
    } catch (error: any) {
      setDownloadStatus(`❌ Failed to save sector mapping: ${error.response?.data?.detail || error.message}`);
    } finally {
      setSavingMapping(false);
    }
  };
  
  const handleTrain = async () => {
    setTrainLoading(true);
    setTrainStatus('');
    
    try {
      const response = await axios.post(`${API_BASE_URL}/api/train`, {
        stock_code: trainStockCode,
        model_type: selectedModelType,
        lookback: lookback,
        epochs: epochs
      });
      
      if (response.data.status === 'success') {
        setTrainStatus(`✅ Training successful! Model: ${selectedModelType.toUpperCase()}, Stock: ${trainStockCode}, MAE: ${response.data.metrics.mae.toFixed(2)}, R²: ${response.data.metrics.r2.toFixed(4)}`);
        await fetchSingleModelStatus(trainStockCode);
        await fetchAvailableStocks();
      }
    } catch (error: any) {
      setTrainStatus(`❌ Training failed: ${error.response?.data?.detail || error.message}`);
    } finally {
      setTrainLoading(false);
    }
  };
  
  const handleTrainAll = async () => {
    if (availableStocks.length === 0) {
      setTrainStatus('❌ No stocks available to train. Please download stock data first.');
      return;
    }
    
    setTrainAllLoading(true);
    setTrainStatus('');
    setTrainProgress({ current: 0, total: availableStocks.length, currentStock: '', currentModel: selectedModelType });
    
    let successCount = 0;
    let failCount = 0;
    const results: string[] = [];
    
    for (let i = 0; i < availableStocks.length; i++) {
      const stock = availableStocks[i];
      setTrainProgress({ 
        current: i + 1, 
        total: availableStocks.length, 
        currentStock: stock.code,
        currentModel: selectedModelType
      });
      
      try {
        const response = await axios.post(`${API_BASE_URL}/api/train`, {
          stock_code: stock.code,
          model_type: selectedModelType,
          lookback: lookback,
          epochs: epochs
        });
        
        if (response.data.status === 'success') {
          successCount++;
          results.push(`✅ ${stock.code} (${selectedModelType.toUpperCase()}): MAE=${response.data.metrics.mae.toFixed(2)}, R²=${response.data.metrics.r2.toFixed(4)}`);
          await fetchSingleModelStatus(stock.code);
        } else {
          failCount++;
          results.push(`❌ ${stock.code} (${selectedModelType.toUpperCase()}): Training failed`);
        }
      } catch (error: any) {
        failCount++;
        results.push(`❌ ${stock.code} (${selectedModelType.toUpperCase()}): ${error.response?.data?.detail || error.message}`);
      }
    }
    
    // Display summary
    const summary = `📊 Training Complete! (Model: ${selectedModelType.toUpperCase()})\nSuccess: ${successCount}, Failed: ${failCount}\n\n${results.join('\n')}`;
    setTrainStatus(summary);
    setTrainProgress({ current: 0, total: 0, currentStock: '', currentModel: '' });
    setTrainAllLoading(false);
    await fetchAvailableStocks();
  };
  
  const updateSectorStocks = (sector: string, stocks: string) => {
    setSectorMapping({
      ...sectorMapping,
      [sector]: stocks.split(',').map(s => s.trim()).filter(s => s)
    });
  };
  
  // 獲取模型狀態的輔助函數
  const getModelStatus = (stockCode: string, modelType: string): string => {
    const status = modelStatusMap[stockCode];
    if (!status) return 'not_trained';
    return status[modelType] || 'not_trained';
  };
  
  return (
    <div>
      <h2>Data Management & Model Training</h2>
      
      <div className="card">
        <h3>📥 Download Stock Data</h3>
        <div className="form-group">
          <label>Stock Codes (comma separated):</label>
          <input
            type="text"
            value={stockCodes}
            onChange={(e) => setStockCodes(e.target.value)}
            placeholder="e.g., 0700.HK,9988.HK,1810.HK"
          />
        </div>
        
        <div className="form-group">
          <label>Date From (optional):</label>
          <input
            type="date"
            value={dateFrom}
            onChange={(e) => setDateFrom(e.target.value)}
          />
        </div>
        
        <div className="form-group">
          <label>Date To (optional):</label>
          <input
            type="date"
            value={dateTo}
            onChange={(e) => setDateTo(e.target.value)}
          />
        </div>
        
        <div className="button-group">
          <button 
            className="btn btn-primary" 
            onClick={handleDownloadStocks}
            disabled={downloadLoading}
          >
            {downloadLoading ? 'Downloading...' : '📊 Download Stocks'}
          </button>
          
          <button 
            className="btn btn-info" 
            onClick={handleDownloadHSI}
            disabled={hsiLoading}
            style={{ backgroundColor: '#17a2b8' }}
          >
            {hsiLoading ? 'Downloading...' : '📈 Download HSI Index'}
          </button>
        </div>
        
        {downloadStatus && (
          <div className={`status-message ${downloadStatus.includes('✅') ? 'status-success' : 'status-error'}`}>
            {downloadStatus}
          </div>
        )}
      </div>
      
      <div className="card">
        <h3>🏭 Sector Configuration</h3>
        <div className="form-group">
          <label>Technology Sector Stocks (comma separated):</label>
          <input
            type="text"
            value={sectorMapping.Technology?.join(', ') || ''}
            onChange={(e) => updateSectorStocks('Technology', e.target.value)}
            placeholder="e.g., 0700.HK, 9988.HK, 1810.HK"
          />
        </div>
        
        <div className="form-group">
          <label>Financial Sector Stocks (comma separated):</label>
          <input
            type="text"
            value={sectorMapping.Financial?.join(', ') || ''}
            onChange={(e) => updateSectorStocks('Financial', e.target.value)}
            placeholder="e.g., 0005.HK, 0939.HK, 3988.HK"
          />
        </div>
        
        <div className="form-group">
          <label>Consumer Sector Stocks (comma separated):</label>
          <input
            type="text"
            value={sectorMapping.Consumer?.join(', ') || ''}
            onChange={(e) => updateSectorStocks('Consumer', e.target.value)}
            placeholder="e.g., 1929.HK, 2020.HK, 0688.HK"
          />
        </div>
        
        <button 
          className="btn btn-success" 
          onClick={handleSaveSectorMapping}
          disabled={savingMapping}
        >
          {savingMapping ? 'Saving...' : '💾 Save Sector Mapping'}
        </button>
      </div>
      
      <div className="card">
        <h3>🤖 Train LSTM/GRU/XGBoost Model</h3>
        
        <div className="form-group">
          <label>Model Type:</label>
          <select 
            value={selectedModelType} 
            onChange={(e) => setSelectedModelType(e.target.value)}
            style={{ width: '100%', padding: '0.75rem', borderRadius: '5px', border: '1px solid #ddd' }}
          >
            <option value="lstm">LSTM (Long Short-Term Memory)</option>
            <option value="gru">GRU (Gated Recurrent Unit)</option>
            <option value="xgboost">XGBoost</option>
          </select>
        </div>
        
        <div className="form-group">
          <label>Training Parameters:</label>
          <div style={{ display: 'flex', gap: '1rem' }}>
            <div style={{ flex: 1 }}>
              <label style={{ fontSize: '0.9rem' }}>Lookback Days:</label>
              <input
                type="number"
                value={lookback}
                onChange={(e) => setLookback(parseInt(e.target.value))}
                min="5"
                max="100"
                style={{ width: '100%' }}
              />
            </div>
            <div style={{ flex: 1 }}>
              <label style={{ fontSize: '0.9rem' }}>Epochs (for LSTM/GRU):</label>
              <input
                type="number"
                value={epochs}
                onChange={(e) => setEpochs(parseInt(e.target.value))}
                min="10"
                max="200"
                style={{ width: '100%' }}
              />
            </div>
          </div>
        </div>
        
        <div className="form-group">
          <label>Select Stock for Single Training:</label>
          <select 
            value={trainStockCode} 
            onChange={(e) => setTrainStockCode(e.target.value)}
          >
            {availableStocks.length > 0 ? (
              availableStocks.map((stock: any) => (
                <option key={stock.code} value={stock.code}>
                  {stock.code} - {stock.name} ({stock.sector})
                </option>
              ))
            ) : (
              <option value="0700.HK">0700.HK</option>
            )}
          </select>
        </div>
        
        <div className="button-group">
          <button 
            className="btn btn-success" 
            onClick={handleTrain}
            disabled={trainLoading}
          >
            {trainLoading ? 'Training...' : `🎯 Train ${selectedModelType.toUpperCase()} (Selected Stock)`}
          </button>
          
          <button 
            className="btn btn-primary" 
            onClick={handleTrainAll}
            disabled={trainAllLoading || availableStocks.length === 0}
            style={{ backgroundColor: '#dc3545' }}
          >
            {trainAllLoading ? 'Training All...' : `🔥 Train All Stocks (${selectedModelType.toUpperCase()})`}
          </button>
        </div>
        
        {trainAllLoading && (
          <div className="status-message status-info" style={{ marginTop: '1rem' }}>
            <strong>Training Progress:</strong> {trainProgress.current} / {trainProgress.total}<br />
            <strong>Currently Training:</strong> {trainProgress.currentStock} ({trainProgress.currentModel.toUpperCase()})
            <div style={{ 
              marginTop: '0.5rem', 
              width: '100%', 
              backgroundColor: '#e0e0e0', 
              borderRadius: '5px',
              overflow: 'hidden'
            }}>
              <div style={{ 
                width: `${(trainProgress.current / trainProgress.total) * 100}%`, 
                backgroundColor: '#28a745', 
                padding: '0.5rem',
                color: 'white',
                textAlign: 'center',
                transition: 'width 0.3s'
              }}>
                {Math.round((trainProgress.current / trainProgress.total) * 100)}%
              </div>
            </div>
          </div>
        )}
        
        {trainStatus && (
          <div className={`status-message ${trainStatus.includes('✅') ? 'status-success' : trainStatus.includes('❌') ? 'status-error' : 'status-info'}`} 
               style={{ 
                 marginTop: '1rem', 
                 maxHeight: '300px', 
                 overflowY: 'auto',
                 whiteSpace: 'pre-wrap',
                 fontFamily: 'monospace',
                 fontSize: '0.85rem'
               }}>
            {trainStatus}
          </div>
        )}
      </div>
      
      <div className="card">
        <h3>📊 Available Stocks & Model Status</h3>
        {availableStocks.length > 0 ? (
          <table style={{ width: '100%', borderCollapse: 'collapse' }}>
            <thead>
              <tr style={{ backgroundColor: '#f8f9fa' }}>
                <th style={{ textAlign: 'left', padding: '10px', borderBottom: '2px solid #ddd' }}>Code</th>
                <th style={{ textAlign: 'left', padding: '10px', borderBottom: '2px solid #ddd' }}>Name</th>
                <th style={{ textAlign: 'left', padding: '10px', borderBottom: '2px solid #ddd' }}>Sector</th>
                <th style={{ textAlign: 'left', padding: '10px', borderBottom: '2px solid #ddd' }}>Date From</th>
                <th style={{ textAlign: 'left', padding: '10px', borderBottom: '2px solid #ddd' }}>Date To</th>
                <th style={{ textAlign: 'right', padding: '10px', borderBottom: '2px solid #ddd' }}>Records</th>
                <th style={{ textAlign: 'center', padding: '10px', borderBottom: '2px solid #ddd' }}>LSTM</th>
                <th style={{ textAlign: 'center', padding: '10px', borderBottom: '2px solid #ddd' }}>GRU</th>
                <th style={{ textAlign: 'center', padding: '10px', borderBottom: '2px solid #ddd' }}>XGBoost</th>
              </tr>
            </thead>
            <tbody>
              {availableStocks.map((stock: any) => {
                const lstmStatus = getModelStatus(stock.code, 'lstm');
                const gruStatus = getModelStatus(stock.code, 'gru');
                const xgboostStatus = getModelStatus(stock.code, 'xgboost');
                
                return (
                  <tr key={stock.code}>
                    <td style={{ padding: '8px', borderBottom: '1px solid #ddd' }}>{stock.code}</td>
                    <td style={{ padding: '8px', borderBottom: '1px solid #ddd' }}>{stock.name}</td>
                    <td style={{ padding: '8px', borderBottom: '1px solid #ddd' }}>
                      <span style={{
                        padding: '2px 8px',
                        borderRadius: '4px',
                        fontSize: '0.85rem',
                        backgroundColor: stock.sector === 'Technology' ? '#FF6B6B' : 
                                       stock.sector === 'Financial' ? '#4ECDC4' : 
                                       stock.sector === 'Consumer' ? '#45B7D1' : '#96CEB4',
                        color: 'white'
                      }}>
                        {stock.sector}
                      </span>
                    </td>
                    <td style={{ padding: '8px', borderBottom: '1px solid #ddd' }}>{stock.date_from}</td>
                    <td style={{ padding: '8px', borderBottom: '1px solid #ddd' }}>{stock.date_to}</td>
                    <td style={{ padding: '8px', borderBottom: '1px solid #ddd', textAlign: 'right' }}>{stock.records}</td>
                    <td style={{ padding: '8px', borderBottom: '1px solid #ddd', textAlign: 'center' }}>
                      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '5px' }}>
                        <span style={{
                          display: 'inline-block',
                          width: '10px',
                          height: '10px',
                          borderRadius: '50%',
                          backgroundColor: lstmStatus === 'trained' ? '#28a745' : '#dc3545'
                        }}></span>
                        <span style={{ fontSize: '0.8rem' }}>
                          {lstmStatus === 'trained' ? '✓' : '✗'}
                        </span>
                      </div>
                    </td>
                    <td style={{ padding: '8px', borderBottom: '1px solid #ddd', textAlign: 'center' }}>
                      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '5px' }}>
                        <span style={{
                          display: 'inline-block',
                          width: '10px',
                          height: '10px',
                          borderRadius: '50%',
                          backgroundColor: gruStatus === 'trained' ? '#28a745' : '#dc3545'
                        }}></span>
                        <span style={{ fontSize: '0.8rem' }}>
                          {gruStatus === 'trained' ? '✓' : '✗'}
                        </span>
                      </div>
                    </td>
                    <td style={{ padding: '8px', borderBottom: '1px solid #ddd', textAlign: 'center' }}>
                      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '5px' }}>
                        <span style={{
                          display: 'inline-block',
                          width: '10px',
                          height: '10px',
                          borderRadius: '50%',
                          backgroundColor: xgboostStatus === 'trained' ? '#28a745' : '#dc3545'
                        }}></span>
                        <span style={{ fontSize: '0.8rem' }}>
                          {xgboostStatus === 'trained' ? '✓' : '✗'}
                        </span>
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        ) : (
          <p>No stock data available. Please download data first.</p>
        )}
      </div>
    </div>
  );
};

export default DataManagement;