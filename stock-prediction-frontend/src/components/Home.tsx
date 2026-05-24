import React from 'react';

const Home: React.FC = () => {
  return (
    <div className="home-container">
      <div className="hero-section">
        <h1>Welcome to Stock Prediction System</h1>
        <p>AI-powered LSTM-based stock price prediction for Hong Kong stocks</p>
      </div>
      
      <div className="features-grid">
        <div className="feature-card">
          <h3>📊 Data Management</h3>
          <p>Download latest stock data from Yahoo Finance and train LSTM models</p>
        </div>
        
        <div className="feature-card">
          <h3>🔍 Stock Analysis</h3>
          <p>Get comprehensive analysis including price prediction, error analysis, and direction accuracy</p>
        </div>
        
        <div className="feature-card">
          <h3>📈 Comparison Report</h3>
          <p>Compare performance across different stocks with visual metrics</p>
        </div>
        
        <div className="feature-card">
          <h3>🤖 LSTM AI Model</h3>
          <p>Deep learning model with technical indicators and HSI correlation analysis</p>
        </div>
      </div>
    </div>
  );
};

export default Home;