# AI Monitoring Dashboard - User Guide

A comprehensive Streamlit web application for monitoring machine learning models and detecting data drift in customer churn prediction.

## 🚀 Quick Start

### Option 1: Interactive Launcher
```bash
python launch_dashboard.py
```

### Option 2: Direct Launch
```bash
# Basic Dashboard
python -m streamlit run streamlit_dashboard.py

# Simple Dashboard (Recommended)
python -m streamlit run simple_evidently_dashboard.py

# Enhanced Dashboard (with Evidently AI)
python -m streamlit run evidently_dashboard.py
```

### Option 3: Test First
```bash
python test_dashboard.py
```

## 📊 Dashboard Features

### 🏠 Overview Page
- **Key Metrics**: Total records, features, churn rate, model count
- **System Status**: Real-time component health monitoring
- **Quick Analytics**: Churn distribution and feature type breakdown
- **Recent Activity**: Dashboard usage tracking

### 📊 Data Analysis Page
- **Dataset Comparison**: Side-by-side reference vs current data
- **Feature Analysis**: Interactive feature selection and distribution comparison
- **Statistical Summary**: Detailed statistics with difference calculations
- **Correlation Matrix**: Feature relationship visualization

### 🔍 Drift Detection Page
- **Drift Simulation**: Adjustable intensity slider (0-50%)
- **Real-time Analysis**: Statistical drift detection using KS tests
- **Visual Results**: Interactive charts showing drift status
- **Detailed Reports**: Feature-wise drift analysis with p-values
- **Risk Assessment**: Automatic severity classification (LOW/MEDIUM/HIGH)

### 🤖 Model Performance Page
- **Multi-Model Evaluation**: Compare Logistic Regression vs Random Forest
- **Performance Metrics**: Accuracy, Precision, Recall, F1-Score, ROC-AUC
- **Radar Charts**: Visual performance comparison
- **Best Model Selection**: Automatic identification of top performer

### 🔮 Predictions Page
- **Interactive Predictions**: Adjustable sample size (5-50 customers)
- **Model Selection**: Choose between trained models
- **Risk Classification**: HIGH/MEDIUM/LOW risk levels
- **Accuracy Tracking**: Real-time prediction accuracy
- **Probability Distribution**: Visual analysis of churn probabilities

## 🎛️ Dashboard Controls

### Sidebar Navigation
- **Quick Stats**: Live metrics display
- **Page Selection**: Easy navigation between features
- **Drift Controls**: Real-time drift simulation

### Interactive Elements
- **Sliders**: Drift intensity, sample sizes
- **Dropdowns**: Feature selection, model choice
- **Buttons**: Generate reports, simulate drift, reset data
- **Charts**: Clickable and zoomable visualizations

## 📈 Key Visualizations

### Charts Available
1. **Pie Charts**: Churn distribution, feature types
2. **Histograms**: Feature distributions, probability distributions
3. **Bar Charts**: Drift detection results, feature importance
4. **Radar Charts**: Model performance comparison
5. **Heatmaps**: Feature correlation matrices
6. **Line Charts**: Threshold indicators for risk levels

### Interactive Features
- **Zoom & Pan**: All Plotly charts support interaction
- **Hover Information**: Detailed data on mouse hover
- **Legend Toggle**: Click to show/hide data series
- **Download**: Export charts as PNG/HTML

## 🔧 Technical Details

### Data Pipeline
- **Automatic Loading**: Cached data loading for performance
- **Real-time Processing**: On-demand drift simulation
- **Memory Efficient**: Optimized data handling for large datasets

### Model Integration
- **Multi-Model Support**: Logistic Regression + Random Forest
- **Cached Loading**: Models loaded once and reused
- **Error Handling**: Graceful degradation if models unavailable

### Performance Optimization
- **Streamlit Caching**: `@st.cache_data` and `@st.cache_resource`
- **Lazy Loading**: Components loaded only when needed
- **Efficient Updates**: Minimal recomputation on interactions

## 🚨 Troubleshooting

### Common Issues

#### Dashboard Won't Start
```bash
# Check if Streamlit is installed
python -c "import streamlit; print(streamlit.__version__)"

# Install if missing
pip install streamlit

# Try alternative launch
python -m streamlit run simple_evidently_dashboard.py --server.port 8502
```

#### Models Not Loading
```bash
# Train models first
python train_model.py

# Check model files exist
ls models/
```

#### Data Loading Errors
```bash
# Verify data file exists
ls data/customer_churn.csv

# Test data loading
python data_preparation.py
```

#### Import Errors
```bash
# Install missing dependencies
pip install -r requirements.txt

# Test components
python test_dashboard.py
```

### Performance Issues

#### Slow Loading
- **Clear Cache**: Use browser refresh (Ctrl+F5)
- **Restart Dashboard**: Stop and restart Streamlit server
- **Check Memory**: Ensure sufficient RAM available

#### Chart Rendering Issues
- **Browser Compatibility**: Use Chrome/Firefox for best experience
- **JavaScript Enabled**: Ensure JS is enabled in browser
- **Clear Browser Cache**: Clear cookies and cache

## 📊 Dashboard Architecture

### File Structure
```
├── streamlit_dashboard.py          # Basic dashboard
├── simple_evidently_dashboard.py   # Recommended dashboard
├── evidently_dashboard.py          # Enhanced with Evidently AI
├── launch_dashboard.py             # Interactive launcher
├── test_dashboard.py               # Component testing
└── DASHBOARD_README.md             # This guide
```

### Component Dependencies
```
Dashboard
├── Data Pipeline (data_preparation.py)
├── Model Pipeline (model_utils.py)
├── Drift Analysis (drift_analysis.py)
└── Visualization (Plotly/Streamlit)
```

## 🎯 Usage Scenarios

### 1. Daily Monitoring
- Launch dashboard each morning
- Check overview metrics
- Review any drift alerts
- Monitor model performance

### 2. Drift Investigation
- Navigate to Drift Detection page
- Simulate different drift intensities
- Analyze affected features
- Generate detailed reports

### 3. Model Comparison
- Go to Model Performance page
- Compare accuracy metrics
- Review radar charts
- Select best performing model

### 4. Prediction Analysis
- Use Predictions page
- Test different sample sizes
- Analyze risk distributions
- Validate model accuracy

## 🔄 Workflow Integration

### Development Workflow
1. **Data Updates**: Refresh data → Dashboard auto-updates
2. **Model Retraining**: New models → Dashboard detects automatically
3. **Drift Monitoring**: Continuous monitoring → Alerts when thresholds exceeded
4. **Performance Tracking**: Historical comparison → Trend analysis

### Production Deployment
1. **Scheduled Runs**: Cron jobs for regular dashboard updates
2. **Alert Integration**: Connect to monitoring systems
3. **Report Generation**: Automated report creation and distribution
4. **API Integration**: Connect to real-time data sources

## 📋 Best Practices

### Dashboard Usage
- **Regular Monitoring**: Check dashboard daily for drift alerts
- **Threshold Setting**: Adjust drift sensitivity based on business needs
- **Model Validation**: Regularly compare model performance
- **Documentation**: Keep notes on significant drift events

### Performance Tips
- **Cache Management**: Clear cache when data updates
- **Browser Choice**: Use modern browsers for best performance
- **Screen Resolution**: Use wide screens for optimal layout
- **Network**: Ensure stable internet for cloud deployments

## 🆘 Support

### Getting Help
1. **Test Components**: Run `python test_dashboard.py`
2. **Check Logs**: Look at Streamlit console output
3. **Verify Files**: Ensure all required files exist
4. **Update Dependencies**: Run `pip install -r requirements.txt`

### Common Solutions
- **Port Conflicts**: Use `--server.port 8502` for alternative port
- **Permission Issues**: Run with appropriate user permissions
- **Memory Issues**: Close other applications to free RAM
- **Browser Issues**: Try incognito/private browsing mode

---

## 🎉 Success Indicators

Your dashboard is working correctly when you see:
- ✅ All pages load without errors
- ✅ Charts render properly with data
- ✅ Drift simulation works smoothly
- ✅ Model predictions generate successfully
- ✅ No error messages in console

**Happy Monitoring!** 🚀📊🔍