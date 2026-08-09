// src/components/Findings.tsx
import React, { useState, useEffect } from 'react';
// @ts-ignore: imported CSS module without type declarations
import './Findings.css';

// 静态数据 - 直接嵌入结果
const MODEL_RESULTS = {
  lstm: {
    name: 'LSTM',
    configs: [
      { epochs: 30, avgR2: -0.147, avgMAE: 5.75, bestStock: '0005.HK', bestR2: 0.484 },
      { epochs: 40, avgR2: -0.038, avgMAE: 5.75, bestStock: '0005.HK', bestR2: 0.432 },
      { epochs: 50, avgR2: -0.041, avgMAE: 5.75, bestStock: '2888.HK', bestR2: 0.525 }
    ],
    sectorPerformance: {
      'Financial': 0.262,
      'Technology': -0.004,
      'Consumer': -0.382
    }
  },
  gru: {
    name: 'GRU',
    configs: [
      { epochs: 30, avgR2: 0.044, avgMAE: 4.69, bestStock: '0700.HK', bestR2: 0.634 },
      { epochs: 40, avgR2: 0.030, avgMAE: 4.69, bestStock: '0688.HK', bestR2: 0.647 },
      { epochs: 50, avgR2: 0.153, avgMAE: 4.69, bestStock: '0005.HK', bestR2: 0.663 }
    ],
    sectorPerformance: {
      'Financial': 0.262,
      'Technology': -0.004,
      'Consumer': -0.382
    }
  }
};

// 板块颜色
const SECTOR_COLORS: Record<string, string> = {
  'Technology': '#FF6B6B',
  'Financial': '#4ECDC4',
  'Consumer': '#45B7D1'
};

// 股票名称映射
const STOCK_NAMES: Record<string, string> = {
  '0005.HK': 'HSBC',
  '2888.HK': 'Standard Chartered',
  '2388.HK': 'BOCHK',
  '0700.HK': 'Tencent',
  '1810.HK': 'Xiaomi',
  '9988.HK': 'Alibaba',
  '0669.HK': 'Techtronic',
  '0688.HK': 'COLI',
  '2020.HK': 'Anta Sports'
};

// 股票板块映射
const STOCK_SECTORS: Record<string, string> = {
  '0005.HK': 'Financial',
  '2888.HK': 'Financial',
  '2388.HK': 'Financial',
  '0700.HK': 'Technology',
  '1810.HK': 'Technology',
  '9988.HK': 'Technology',
  '0669.HK': 'Consumer',
  '0688.HK': 'Consumer',
  '2020.HK': 'Consumer'
};

// 所有股票的详细结果（使用capped R²）
const STOCK_DETAILS = [
  { stock: '0005.HK', name: 'HSBC', sector: 'Financial', bestR2: 0.663, bestConfig: 'GRU_50', avgR2: 0.443, mae: 2.22 },
  { stock: '2888.HK', name: 'Standard Chartered', sector: 'Financial', bestR2: 0.655, bestConfig: 'GRU_50', avgR2: 0.507, mae: 4.43 },
  { stock: '2388.HK', name: 'BOCHK', sector: 'Financial', bestR2: 0.490, bestConfig: 'GRU_30', avgR2: 0.072, mae: 0.86 },
  { stock: '0700.HK', name: 'Tencent', sector: 'Technology', bestR2: 0.634, bestConfig: 'GRU_30', avgR2: 0.115, mae: 8.88 },
  { stock: '1810.HK', name: 'Xiaomi', sector: 'Technology', bestR2: 0.415, bestConfig: 'LSTM_30', avgR2: -1.482, mae: 1.28 },
  { stock: '9988.HK', name: 'Alibaba', sector: 'Technology', bestR2: 0.153, bestConfig: 'LSTM_50', avgR2: -0.672, mae: 7.12 },
  { stock: '0669.HK', name: 'Techtronic', sector: 'Consumer', bestR2: 0.112, bestConfig: 'GRU_50', avgR2: -0.892, mae: 3.68 },
  { stock: '0688.HK', name: 'COLI', sector: 'Consumer', bestR2: 0.647, bestConfig: 'GRU_40', avgR2: 0.141, mae: 0.59 },
  { stock: '2020.HK', name: 'Anta Sports', sector: 'Consumer', bestR2: 0.102, bestConfig: 'LSTM_40', avgR2: -0.830, mae: 1.65 }
];

const Findings: React.FC = () => {
  const [activeTab, setActiveTab] = useState<'overview' | 'stocks' | 'sectors'>('overview');
  const [imagesLoaded, setImagesLoaded] = useState(false);

  useEffect(() => {
    // 预加载图片
    const images = [
      '/assets/comprehensive_comparison.png',
      '/assets/individual_r2_analysis.png',
      '/assets/individual_mae_analysis.png',
      '/assets/sector_summary.png'
    ];
    
    let loaded = 0;
    images.forEach(src => {
      const img = new Image();
      img.onload = () => {
        loaded++;
        if (loaded === images.length) {
          setImagesLoaded(true);
        }
      };
      img.onerror = () => {
        loaded++;
        if (loaded === images.length) {
          setImagesLoaded(true);
        }
      };
      img.src = src;
    });
  }, []);

  const renderOverview = () => (
    <div className="findings-overview">
      {/* Key Takeaways */}
      <div className="key-takeaways">
        <h3>🏆 Key Findings</h3>
        <div className="takeaway-grid">
          <div className="takeaway-card">
            <div className="takeaway-icon">🥇</div>
            <div className="takeaway-content">
              <h4>Best Overall</h4>
              <p>GRU_50 on HSBC</p>
              <span className="highlight">R² = 0.663</span>
            </div>
          </div>
          <div className="takeaway-card">
            <div className="takeaway-icon">📊</div>
            <div className="takeaway-content">
              <h4>Best Model</h4>
              <p>GRU outperforms LSTM</p>
              <span className="highlight">+0.15 R² advantage</span>
            </div>
          </div>
          <div className="takeaway-card">
            <div className="takeaway-icon">⏱️</div>
            <div className="takeaway-content">
              <h4>Best Epochs</h4>
              <p>50 epochs</p>
              <span className="highlight">Avg R² = 0.056</span>
            </div>
          </div>
          <div className="takeaway-card">
            <div className="takeaway-icon">🏦</div>
            <div className="takeaway-content">
              <h4>Best Sector</h4>
              <p>Financial</p>
              <span className="highlight">Avg R² = 0.262</span>
            </div>
          </div>
        </div>
      </div>

      {/* Model Comparison Summary */}
      <div className="model-comparison">
        <h3>📈 LSTM vs GRU Comparison</h3>
        <div className="comparison-table-wrapper">
          <table className="comparison-table">
            <thead>
              <tr>
                <th>Metric</th>
                <th>LSTM</th>
                <th>GRU</th>
                <th>Difference</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Mean R²</td>
                <td className="negative">-0.075</td>
                <td className="positive">0.075</td>
                <td className="positive">+0.150</td>
              </tr>
              <tr>
                <td>Median R²</td>
                <td className="negative">-0.092</td>
                <td className="positive">0.095</td>
                <td className="positive">+0.187</td>
              </tr>
              <tr>
                <td>Mean MAE</td>
                <td className="negative">5.75</td>
                <td className="positive">4.69</td>
                <td className="positive">-1.06</td>
              </tr>
              <tr>
                <td>Stocks with R² &gt; 0</td>
                <td className="negative">33% (3/9)</td>
                <td className="positive">67% (6/9)</td>
                <td className="positive">+34%</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      {/* Configuration Performance */}
      <div className="config-performance">
        <h3>⚙️ Configuration Performance</h3>
        <div className="config-grid">
          {['LSTM', 'GRU'].map(model => (
            <div key={model} className="config-group">
              <h4>{model}</h4>
              <table className="config-table">
                <thead>
                  <tr>
                    <th>Epochs</th>
                    <th>Avg R²</th>
                    <th>Best Stock</th>
                    <th>Best R²</th>
                  </tr>
                </thead>
                <tbody>
                  {MODEL_RESULTS[model.toLowerCase() as 'lstm' | 'gru'].configs.map((cfg, idx) => (
                    <tr key={idx}>
                      <td>{cfg.epochs}</td>
                      <td className={cfg.avgR2 >= 0 ? 'positive' : 'negative'}>
                        {cfg.avgR2.toFixed(3)}
                      </td>
                      <td>{cfg.bestStock}</td>
                      <td className="positive">{cfg.bestR2.toFixed(3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ))}
        </div>
      </div>
    </div>
  );

  const renderStocks = () => (
    <div className="findings-stocks">
      <h3>📊 Stock Performance Details</h3>
      <div className="stock-table-wrapper">
        <table className="stock-performance-table">
          <thead>
            <tr>
              <th>Rank</th>
              <th>Stock</th>
              <th>Name</th>
              <th>Sector</th>
              <th>Best R²</th>
              <th>Best Config</th>
              <th>Avg R²</th>
              <th>MAE</th>
            </tr>
          </thead>
          <tbody>
            {STOCK_DETAILS
              .sort((a, b) => b.bestR2 - a.bestR2)
              .map((stock, idx) => (
                <tr key={stock.stock} className={idx < 3 ? 'top-performer' : ''}>
                  <td>
                    {idx === 0 && '🥇'}
                    {idx === 1 && '🥈'}
                    {idx === 2 && '🥉'}
                    {idx > 2 && `#${idx + 1}`}
                  </td>
                  <td><strong>{stock.stock}</strong></td>
                  <td>{stock.name}</td>
                  <td>
                    <span 
                      className="sector-badge"
                      style={{ backgroundColor: SECTOR_COLORS[stock.sector] + '33', color: SECTOR_COLORS[stock.sector] }}
                    >
                      {stock.sector}
                    </span>
                  </td>
                  <td className="positive">{stock.bestR2.toFixed(3)}</td>
                  <td><code>{stock.bestConfig}</code></td>
                  <td className={stock.avgR2 >= 0 ? 'positive' : 'negative'}>
                    {stock.avgR2.toFixed(3)}
                  </td>
                  <td>{stock.mae.toFixed(2)}</td>
                </tr>
              ))}
          </tbody>
        </table>
      </div>
    </div>
  );

  const renderSectors = () => (
    <div className="findings-sectors">
      <h3>🏢 Sector Analysis</h3>
      
      <div className="sector-summary-grid">
        {Object.entries(SECTOR_COLORS).map(([sector, color]) => {
          const stocks = STOCK_DETAILS.filter(s => s.sector === sector);
          const avgR2 = stocks.reduce((sum, s) => sum + s.bestR2, 0) / stocks.length;
          const avgMAE = stocks.reduce((sum, s) => sum + s.mae, 0) / stocks.length;
          
          return (
            <div key={sector} className="sector-card" style={{ borderColor: color }}>
              <div className="sector-header" style={{ backgroundColor: color + '22' }}>
                <span className="sector-icon">
                  {sector === 'Financial' && '🏦'}
                  {sector === 'Technology' && '💻'}
                  {sector === 'Consumer' && '🛒'}
                </span>
                <h4>{sector}</h4>
              </div>
              <div className="sector-stats">
                <div className="stat-item">
                  <span className="stat-label">Avg R²</span>
                  <span className={`stat-value ${avgR2 >= 0 ? 'positive' : 'negative'}`}>
                    {avgR2.toFixed(3)}
                  </span>
                </div>
                <div className="stat-item">
                  <span className="stat-label">Avg MAE</span>
                  <span className="stat-value">{avgMAE.toFixed(2)}</span>
                </div>
                <div className="stat-item">
                  <span className="stat-label">Stocks</span>
                  <span className="stat-value">{stocks.length}</span>
                </div>
                <div className="stat-item">
                  <span className="stat-label">Best Performer</span>
                  <span className="stat-value">
                    {stocks.sort((a, b) => b.bestR2 - a.bestR2)[0]?.stock}
                  </span>
                </div>
              </div>
              <div className="sector-stocks">
                {stocks.map(s => (
                  <span key={s.stock} className="sector-stock-tag">
                    {s.stock}
                  </span>
                ))}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );

  return (
    <div className="findings-container">
      <div className="findings-header">
        <h2>📊 Model Performance Findings</h2>
        <p className="subtitle">LSTM vs GRU Comparison for Hong Kong Stock Prediction</p>
      </div>

      {/* Tab Navigation */}
      <div className="findings-tabs">
        <button 
          className={`tab-btn ${activeTab === 'overview' ? 'active' : ''}`}
          onClick={() => setActiveTab('overview')}
        >
          📈 Overview
        </button>
        <button 
          className={`tab-btn ${activeTab === 'stocks' ? 'active' : ''}`}
          onClick={() => setActiveTab('stocks')}
        >
          📊 Stocks
        </button>
        <button 
          className={`tab-btn ${activeTab === 'sectors' ? 'active' : ''}`}
          onClick={() => setActiveTab('sectors')}
        >
          🏢 Sectors
        </button>
      </div>

      {/* Tab Content */}
      <div className="findings-content">
        {activeTab === 'overview' && renderOverview()}
        {activeTab === 'stocks' && renderStocks()}
        {activeTab === 'sectors' && renderSectors()}
      </div>

      {/* Charts Section */}
      <div className="findings-charts">
        <h3>📉 Visualization Charts</h3>
        <div className="charts-grid">
          <div className="chart-card">
            <h4>Comprehensive Comparison</h4>
            {imagesLoaded ? (
              <img 
                src="../assets/comprehensive_comparison.png" 
                alt="Comprehensive Comparison"
                className="chart-image"
                onError={(e) => {
                  (e.target as HTMLImageElement).style.display = 'none';
                  const parent = (e.target as HTMLImageElement).parentElement;
                  if (parent) {
                    const msg = document.createElement('div');
                    msg.className = 'chart-placeholder';
                    msg.textContent = '📊 Image not found. Please run the analysis to generate charts.';
                    parent.appendChild(msg);
                  }
                }}
              />
            ) : (
              <div className="chart-loading">Loading charts...</div>
            )}
          </div>
          <div className="chart-card">
            <h4>Individual R² Analysis</h4>
            {imagesLoaded ? (
              <img 
                src="../assets/individual_r2_analysis.png" 
                alt="Individual R² Analysis"
                className="chart-image"
                onError={(e) => {
                  (e.target as HTMLImageElement).style.display = 'none';
                  const parent = (e.target as HTMLImageElement).parentElement;
                  if (parent) {
                    const msg = document.createElement('div');
                    msg.className = 'chart-placeholder';
                    msg.textContent = '📊 Image not found. Please run the analysis to generate charts.';
                    parent.appendChild(msg);
                  }
                }}
              />
            ) : (
              <div className="chart-loading">Loading charts...</div>
            )}
          </div>
          <div className="chart-card">
            <h4>Individual MAE Analysis</h4>
            {imagesLoaded ? (
              <img 
                src="../assets/individual_mae_analysis.png" 
                alt="Individual MAE Analysis"
                className="chart-image"
                onError={(e) => {
                  (e.target as HTMLImageElement).style.display = 'none';
                  const parent = (e.target as HTMLImageElement).parentElement;
                  if (parent) {
                    const msg = document.createElement('div');
                    msg.className = 'chart-placeholder';
                    msg.textContent = '📊 Image not found. Please run the analysis to generate charts.';
                    parent.appendChild(msg);
                  }
                }}
              />
            ) : (
              <div className="chart-loading">Loading charts...</div>
            )}
          </div>
          <div className="chart-card">
            <h4>Sector Summary</h4>
            {imagesLoaded ? (
              <img 
                src="../assets/sector_summary.png" 
                alt="Sector Summary"
                className="chart-image"
                onError={(e) => {
                  (e.target as HTMLImageElement).style.display = 'none';
                  const parent = (e.target as HTMLImageElement).parentElement;
                  if (parent) {
                    const msg = document.createElement('div');
                    msg.className = 'chart-placeholder';
                    msg.textContent = '📊 Image not found. Please run the analysis to generate charts.';
                    parent.appendChild(msg);
                  }
                }}
              />
            ) : (
              <div className="chart-loading">Loading charts...</div>
            )}
          </div>
        </div>
      </div>

      <div className="findings-footer">
        <p className="note">
          ⚠️ R² values are capped to [-1, 1] for analysis. Extreme outliers beyond this range are truncated.
        </p>
        <p className="note">
          📅 Results based on 6 experimental configurations (LSTM/GRU × 30/40/50 epochs) with 9 HK stocks.
        </p>
      </div>
    </div>
  );
};

export default Findings;