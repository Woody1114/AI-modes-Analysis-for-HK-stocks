import React, { useState } from 'react';
import axios from 'axios';

const API_BASE_URL = 'http://localhost:8000';

const ComparisonReport: React.FC = () => {
  const [selectedModelType, setSelectedModelType] = useState<string>('lstm');
  const [comparisonImage, setComparisonImage] = useState<string>('');
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string>('');
  
  const handleGenerateReport = async () => {
    setLoading(true);
    setError('');
    setComparisonImage('');
    
    try {
      const response = await axios.get(`${API_BASE_URL}/api/comparison_report/${selectedModelType}`, {
        responseType: 'blob'
      });
      
      const imageUrl = URL.createObjectURL(response.data);
      setComparisonImage(imageUrl);
    } catch (error: any) {
      if (error.response?.status === 404) {
        setError(`No trained ${selectedModelType.toUpperCase()} models found. Please train at least one model first.`);
      } else {
        setError(`Failed to generate report: ${error.response?.data?.detail || error.message}`);
      }
    } finally {
      setLoading(false);
    }
  };
  
  return (
    <div>
      <h2>Stock & Sector Comparison Report</h2>
      
      <div className="card">
        <h3>Generate Performance Comparison Report</h3>
        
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
        
        <button 
          className="btn btn-primary" 
          onClick={handleGenerateReport}
          disabled={loading}
        >
          {loading ? 'Generating Report...' : `📊 Generate ${selectedModelType.toUpperCase()} Comparison Report`}
        </button>
        
        {error && (
          <div className="status-message status-error" style={{ marginTop: '1rem' }}>
            {error}
          </div>
        )}
      </div>
      
      {comparisonImage && (
        <div className="card">
          <h3>{selectedModelType.toUpperCase()} Model Performance Comparison</h3>
          <img src={comparisonImage} alt="Comparison Report" className="comparison-image" />
          <div className="button-group" style={{ marginTop: '1rem' }}>
            <a 
              href={comparisonImage} 
              download={`comparison_${selectedModelType}.png`}
              className="btn btn-primary"
            >
              Download Report
            </a>
          </div>
        </div>
      )}
    </div>
  );
};

export default ComparisonReport;