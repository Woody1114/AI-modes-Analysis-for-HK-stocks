import React from 'react';
import { BrowserRouter as Router, Routes, Route, Link } from 'react-router-dom';
import Home from './components/Home';
import DataManagement from './components/DataManagement';
import StockAnalysis from './components/StockAnalysis';
import ComparisonReport from './components/ComparisonReport';
import Findings from './components/Findings';
// @ts-ignore: imported CSS module without type declarations
import './App.css';

const App: React.FC = () => {
  return (
    <Router>
      <div className="app">
        <nav className="navbar">
          <div className="nav-container">
            <div className="nav-brand">
              <h1>📈 Stock Prediction System</h1>
            </div>
            <ul className="nav-menu">
              <li className="nav-item">
                <Link to="/" className="nav-link">Home</Link>
              </li>
              <li className="nav-item">
                <Link to="/data-management" className="nav-link">Data & Training</Link>
              </li>
              <li className="nav-item">
                <Link to="/analysis" className="nav-link">Stock Analysis</Link>
              </li>
              <li className="nav-item">
                <Link to="/comparison" className="nav-link">Comparison Report</Link>
              </li>
              <li className="nav-item">
                <Link to="/findings" className="nav-link">📊 Findings</Link>
              </li>
            </ul>
          </div>
        </nav>
        
        <main className="main-content">
          <Routes>
            <Route path="/" element={<Home />} />
            <Route path="/data-management" element={<DataManagement />} />
            <Route path="/analysis" element={<StockAnalysis />} />
            <Route path="/comparison" element={<ComparisonReport />} />
            <Route path="/findings" element={<Findings />} />
          </Routes>
        </main>
      </div>
    </Router>
  );
};

export default App;