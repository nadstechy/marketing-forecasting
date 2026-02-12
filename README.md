# Marketing Spend Analysis & Forecasting Platform

A comprehensive marketing analytics platform that generates synthetic marketing data, trains linear regression models, and forecasts future sales - all with an interactive Streamlit UI and LangChain-powered AI agents.

## 🎯 Features

- **📊 Synthetic Data Generation**: Create realistic marketing spend data (TV, Digital, Print, Radio)
- **🤖 Linear Regression Modeling**: Traditional least-squares fitting with interpretable coefficients
- **🔮 Sales Forecasting**: 12-month projections using model coefficients
- **📈 Interactive Visualizations**: 
  - Actual vs Predicted sales charts
  - S-Curve analysis (cumulative growth)
  - Marketing spend distribution
  - Confidence interval forecasts
- **🤖 LangChain AI Agent**: Natural language interaction via OpenAI-compatible API (Ollama)
- **🚀 Streamlit Dashboard**: Web-based interactive UI
- **💾 Data Export**: CSV generation for external analysis

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- [Ollama](https://ollama.ai) (for AI agent features)

### Installation

```bash
# Clone the repository
git clone https://github.com/nadstechy/marketing-forecasting.git
cd marketing-forecasting

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Start Ollama (optional, for AI agent)
ollama run kimi-k2.5:cloud  # or any model you prefer
```

### Option 1: Launch Streamlit UI
```bash
streamlit run ui/app.py
```
Access at: **http://localhost:8501**

### Option 2: Run CLI Workflow
```bash
python main.py --workflow
```

### Option 3: Run Simple Demo
```bash
python demo.py
```

### Option 4: Quick Start Script
```bash
chmod +x start.sh
./start.sh
```

## 📂 Project Structure

```
marketing_forecasting/
├── agents/
│   └── marketing_agent.py      # LangChain AI agent implementation
├── src/
│   ├── data_generator.py       # Synthetic marketing data generator
│   └── forecast_model.py       # Linear regression model & forecasting
├── ui/
│   └── app.py                  # Streamlit interactive dashboard
├── data/                       # Generated CSV files (auto-created)
├── visualizations/             # Exported charts (auto-created)
├── main.py                     # CLI entry point
├── demo.py                     # Standalone demo (no sklearn required)
├── langchain_integration.py    # LangChain orchestration demo
├── requirements.txt            # Python dependencies
├── start.sh                    # Quick start script
└── README.md                   # This file
```

## 📊 How It Works

### 1. Data Generation
Generates synthetic marketing spend data with realistic correlations:
- **TV Spends**: Traditional advertising
- **Digital Spends**: Online marketing
- **Print Spends**: Print media
- **Radio Spends**: Radio campaigns
- **Target Sales**: Outcome variable (correlated with spends)

### 2. Linear Regression Model
Fits the equation:
```
Sales = β₀ + β₁(TV) + β₂(Digital) + β₃(Print) + β₄(Radio) + ε
```

Where coefficients represent the **ROI per $1k spent** on each channel.

### 3. Forecasting
Uses trained coefficients to simulate future months:
- Calculates historical spend trends
- Projects future spend levels
- Applies model coefficients to predict sales

### 4. Visualization
Creates interactive charts:
- **Actual vs Predicted**: Model validation
- **S-Curves**: Cumulative sales growth patterns
- **Spend Distribution**: Channel allocation analysis
- **Confidence Intervals**: Uncertainty visualization

## 💻 Usage Examples

### Python API
```python
from src.data_generator import generate_marketing_spends_data
from src.forecast_model import MarketingForecastModel

# Generate data
data = generate_marketing_spends_data(24)

# Train model
model = MarketingForecastModel()
metrics = model.fit(data)
print(f"R² Score: {metrics['test_r2']:.4f}")
print(f"Coefficients: {metrics['coefficients']}")

# Predict
predictions = model.predict(data)

# Forecast
forecast = model.simulate_next_months(data, 12)
```

### AI Agent Commands
- `"Generate 24 months of marketing data"`
- `"Train the linear regression model"`
- `"Analyze marketing ROI"`
- `"Forecast next 12 months"`
- `"Which channel has the highest ROI?"`

## 📦 Dependencies

- **pandas** >= 2.0.0 - Data manipulation
- **numpy** >= 1.24.0 - Numerical operations
- **scikit-learn** >= 1.3.0 - Linear regression
- **plotly** >= 5.15.0 - Interactive charts
- **streamlit** >= 1.29.0 - Web UI
- **langchain** >= 0.1.0 - AI agent framework
- **langchain-core** >= 0.1.0 - Core LangChain components

See `requirements.txt` for complete list.

## 🎨 Streamlit UI Features

The interactive dashboard includes:

1. **Home**: Overview and quick stats
2. **Data Generation**: Configure and create datasets
3. **Model Training**: Train and view coefficients
4. **Forecast**: Simulate future months
5. **Visualization**: Interactive charts (Plotly)
6. **AI Agent**: Natural language query interface

## 🛠️ Configuration

### Ollama Setup (Optional)
To use the AI agent with Ollama:

1. Install Ollama: https://ollama.ai
2. Pull a model:
   ```bash
   ollama pull kimi-k2.5:cloud
   ```
3. Ollama runs locally on `http://localhost:11434`

### Environment Variables

Optional: Create `.env` file for configuration:
```
OLLAMA_BASE_URL=http://localhost:11434
DEFAULT_MODEL=kimi-k2.5:cloud
```

## 🔧 Troubleshooting

### Module Not Found Errors
```bash
pip install -r requirements.txt --force-reinstall
```

### Ollama Not Running
```bash
ollama run kimi-k2.5:cloud
```

### Import Errors
Ensure you're in the `marketing_forecasting` directory:
```bash
cd /path/to/marketing_forecasting
source venv/bin/activate
```

### Streamlit Port Conflict
```bash
streamlit run ui/app.py --server.port 8502
```

## 📈 Sample Output

```
🚀 Marketing Spend Analysis

✅ Generated 24 months of data
   - Average monthly sales: $285.47k
   - Total channels: TV, Digital, Print, Radio

✅ Model trained
   - Training R²: 0.9521
   - Testing R²: 0.8912
   - Coefficients:
     • TV: 0.82 (per $1k spent)
     • Digital: 1.21 (per $1k spent)
     • Print: 0.53 (per $1k spent)
     • Radio: 0.41 (per $1k spent)

✅ 12-month forecast generated
   - Projected avg sales: $298.12k/month
   - Saved to: data/forecast_12months.csv
```

## 🔬 Model Interpretation

### Coefficients Explained
Each coefficient represents the expected return in sales (in thousands) for every $1,000 spent:

- **TV: 0.82** → $820 return per $1k spent (82% ROI)
- **Digital: 1.21** → $1,210 return per $1k spent (121% ROI)
- **Print: 0.53** → $530 return per $1k spent (53% ROI)
- **Radio: 0.41** → $410 return per $1k spent (41% ROI)

### R² Score
- **0.90-1.00**: Excellent fit
- **0.70-0.90**: Good fit
- **0.50-0.70**: Moderate fit
- **< 0.50**: Poor fit (consider more factors)

## 📚 Documentation

- `src/data_generator.py`: Data synthesis documentation
- `src/forecast_model.py`: Model implementation details
- `agents/marketing_agent.py`: Agent configuration guide
- `ui/app.py`: UI component reference

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

MIT License - See LICENSE file for details

## 🎯 Future Enhancements

- [ ] Support for additional ML models (Random Forest, XGBoost)
- [ ] Real data import from CSV/Excel
- [ ] Advanced seasonality modeling
- [ ] Multi-touch attribution
- [ ] Budget optimization recommender
- [ ] API endpoint for integration

## 👨‍💻 Author

**nadstechy**
- GitHub: [@nadstechy](https://github.com/nadstechy)

## 🙏 Acknowledgments

- LangChain for the agent framework
- Streamlit for the UI platform
- Ollama for local LLM hosting
- scikit-learn for the regression model

---

<p align="center">Made with ❤️ for marketing analytics</p>