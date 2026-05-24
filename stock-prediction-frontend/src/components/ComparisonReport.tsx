import React, { useState } from 'react';
import axios from 'axios';

const API_BASE_URL = 'http://localhost:8000';

const ComparisonReport: React.FC = () => {
  const [comparisonImage, setComparisonImage] = useState<string>('');
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string>('');
  
  const handleGenerateReport = async () => {
    setLoading(true);
    setError('');
    setComparisonImage('');
    
    try {
      const response = await axios.get(`${API_BASE_URL}/api/comparison_report`, {
        responseType: 'blob'
      });
      
      const imageUrl = URL.createObjectURL(response.data);
      setComparisonImage(imageUrl);
    } catch (error: any) {
      if (error.response?.status === 404) {
        setError('No trained models found. Please train at least one model first.');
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
        <p>This report compares all trained models based on:</p>
        <ul style={{ marginTop: '1rem', marginBottom: '1rem', marginLeft: '1.5rem' }}>
          <li><strong>By Stock:</strong> Mean Absolute Error (MAE), R² Score, Future Prediction, Comprehensive Score</li>
          <li><strong>By Sector:</strong> Average MAE and R² Score for Technology, Financial, and Consumer sectors</li>
          <li><strong>Color Coding:</strong> Technology (Red), Financial (Teal), Consumer (Blue)</li>
        </ul>
        
        <button 
          className="btn btn-primary" 
          onClick={handleGenerateReport}
          disabled={loading}
        >
          {loading ? 'Generating Report...' : '📊 Generate Comparison Report'}
        </button>
        
        {error && (
          <div className="status-message status-error" style={{ marginTop: '1rem' }}>
            {error}
          </div>
        )}
      </div>
      
      {comparisonImage && (
        <div className="card">
          <h3>Model Performance Comparison (6-in-1 Report)</h3>
          <img src={comparisonImage} alt="Comparison Report" className="comparison-image" />
          <div className="button-group" style={{ marginTop: '1rem' }}>
            <a 
              href={comparisonImage} 
              download="comparison_report.png"
              className="btn btn-primary"
            >
              Download Comparison Report
            </a>
          </div>
        </div>
      )}
    </div>
  );
};

export default ComparisonReport;