# 🚀 AI Monitoring Dashboard - Deployment Guide

## 📋 Table of Contents
1. [Local Setup](#local-setup)
2. [Streamlit Community Cloud Deployment](#streamlit-community-cloud-deployment)
3. [Project Structure](#project-structure)
4. [Troubleshooting](#troubleshooting)
5. [Production Considerations](#production-considerations)

---

## 🏠 Local Setup

### Prerequisites
- Python 3.8 or higher
- Git (for cloning repository)
- 4GB+ RAM recommended

### Step 1: Clone/Download Project
```bash
# If using Git
git clone <your-repository-url>
cd ai-monitoring-dashboard

# Or download and extract ZIP file
```

### Step 2: Create Virtual Environment (Recommended)
```bash
# Create virtual environment
python -m venv ai_monitoring_env

# Activate virtual environment
# On Windows:
ai_monitoring_env\Scripts\activate
# On macOS/Linux:
source ai_monitoring_env/bin/activate
```

### Step 3: Install Dependencies
```bash
# Install all required packages
pip install -r requirements.txt

# Verify installation
python -c "import streamlit; print('Streamlit version:', streamlit.__version__)"
```

### Step 4: Prepare Data and Models
```bash
# Test data loading
python data_preparation.py

# Train models (if not already trained)
python train_model.py

# Verify everything works
python test_dashboard.py
```

### Step 5: Launch Dashboard
```bash
# Option 1: Interactive launcher (recommended for first-time users)
python launch_dashboard.py

# Option 2: Direct launch (recommended dashboard)
streamlit run simple_evidently_dashboard.py

# Option 3: Alternative dashboard
streamlit run streamlit_dashboard.py
```

### Step 6: Access Dashboard
- Open your web browser
- Navigate to: `http://localhost:8501`
- The dashboard should load automatically

---

## ☁️ Streamlit Community Cloud Deployment

### Prerequisites
- GitHub account
- Streamlit Community Cloud account (free at share.streamlit.io)

### Step 1: Prepare Repository
```bash
# Ensure all files are committed
git add .
git commit -m "Final project ready for deployment"
git push origin main
```

### Step 2: Required Files for Deployment
Ensure these files exist in your repository root:
- ✅ `requirements.txt` - Dependencies
- ✅ `simple_evidently_dashboard.py` - Main dashboard file
- ✅ `data/customer_churn.csv` - Dataset
- ✅ All Python modules (data_preparation.py, model_utils.py, etc.)

### Step 3: Deploy on Streamlit Cloud
1. **Go to**: https://share.streamlit.io
2. **Sign in** with your GitHub account
3. **Click "New app"**
4. **Configure deployment**:
   - Repository: `your-username/your-repo-name`
   - Branch: `main`
   - Main file path: `simple_evidently_dashboard.py`
   - App URL: Choose your custom URL

### Step 4: Deployment Configuration
Create `.streamlit/config.toml` (optional):
```toml
[theme]
primaryColor = "#1f77b4"
backgroundColor = "#ffffff"
secondaryBackgroundColor = "#f0f2f6"
textColor = "#262730"

[server]
maxUploadSize = 200
enableCORS = false
```

### Step 5: Environment Variables (if needed)
In Streamlit Cloud dashboard:
- Go to "Advanced settings"
- Add any required environment variables
- For this project, no special env vars needed

### Step 6: Monitor Deployment
- Deployment typically takes 2-5 minutes
- Check logs for any errors
- Test all dashboard features once deployed

---

## 📁 Project Structure

### Essential Files for Deployment
```
ai-monitoring-dashboard/
├── 📊 MAIN DASHBOARD
│   └── simple_evidently_dashboard.py    # Primary dashboard file
│
├── 📋 CONFIGURATION
│   ├── requirements.txt                 # Python dependencies
│   └── .streamlit/config.toml          # Streamlit configuration (optional)
│
├── 📊 DATA PIPELINE
│   ├── data_preparation.py              # Data loading and preprocessing
│   ├── model_utils.py                   # Model utilities and classes
│   └── drift_analysis.py                # Statistical drift detection
│
├── 📁 DATA & MODELS
│   ├── data/customer_churn.csv          # Original dataset (required)
│   └── models/*.joblib                  # Pre-trained models (optional)
│
└── 📋 DOCUMENTATION
    ├── README.md                        # Project overview
    ├── DEPLOYMENT_GUIDE.md              # This guide
    └── DASHBOARD_README.md              # User manual
```

### Optional Files (for local development)
- `launch_dashboard.py` - Interactive launcher
- `test_dashboard.py` - Component testing
- `train_model.py` - Model training script
- Other analysis scripts

---

## 🔧 Troubleshooting

### Common Deployment Issues

#### 1. Requirements Installation Fails
```bash
# Solution: Update pip and try again
pip install --upgrade pip
pip install -r requirements.txt

# Alternative: Install packages individually
pip install streamlit pandas numpy scikit-learn plotly
```

#### 2. Data File Not Found
```bash
# Ensure data file exists
ls data/customer_churn.csv

# Check file permissions
chmod 644 data/customer_churn.csv
```

#### 3. Models Not Loading
```bash
# Train models locally first
python train_model.py

# Or modify dashboard to handle missing models gracefully
# (already implemented in simple_evidently_dashboard.py)
```

#### 4. Streamlit Cloud Build Fails
- **Check requirements.txt**: Ensure all dependencies listed
- **File size limits**: Keep files under 100MB each
- **Python version**: Ensure compatibility with Python 3.8+
- **Repository access**: Make sure repo is public or properly configured

#### 5. Dashboard Loads but Features Don't Work
- **Check browser console**: Look for JavaScript errors
- **Clear cache**: Use Ctrl+F5 to refresh
- **Try different browser**: Chrome/Firefox recommended

### Performance Optimization

#### For Large Datasets
```python
# In your dashboard, add these optimizations:
@st.cache_data(ttl=3600)  # Cache for 1 hour
def load_large_dataset():
    return pd.read_csv("data/large_file.csv")

# Use sampling for visualization
sample_data = data.sample(n=1000) if len(data) > 1000 else data
```

#### Memory Management
```python
# Clear cache when needed
if st.button("Clear Cache"):
    st.cache_data.clear()
    st.rerun()
```

---

## 🏭 Production Considerations

### Security
- **Data Privacy**: Ensure no sensitive data in public repos
- **Access Control**: Use Streamlit Cloud's sharing settings
- **HTTPS**: Streamlit Cloud provides HTTPS by default

### Monitoring
- **Usage Analytics**: Enable in Streamlit Cloud settings
- **Error Tracking**: Monitor deployment logs
- **Performance**: Watch for memory/CPU usage

### Scaling
- **Streamlit Cloud Limits**: 
  - 1GB RAM per app
  - 1 CPU core
  - 100MB file size limit
- **Alternative Hosting**: Consider AWS/GCP for larger deployments

### Maintenance
- **Regular Updates**: Keep dependencies updated
- **Model Retraining**: Plan for periodic model updates
- **Data Refresh**: Implement data update workflows

---

## ✅ Pre-Deployment Checklist

### Code Quality
- [ ] All functions have docstrings
- [ ] Code is properly commented
- [ ] No hardcoded paths or credentials
- [ ] Error handling implemented

### Testing
- [ ] `python test_dashboard.py` passes
- [ ] Dashboard loads without errors
- [ ] All features work as expected
- [ ] Tested on different browsers

### Documentation
- [ ] README.md is complete
- [ ] Requirements.txt is accurate
- [ ] Deployment guide is clear
- [ ] User manual is provided

### Repository
- [ ] All files committed to Git
- [ ] Repository is public (for Streamlit Cloud)
- [ ] No sensitive data in repo
- [ ] Clean commit history

---

## 🎯 Success Metrics

Your deployment is successful when:
- ✅ Dashboard loads in under 10 seconds
- ✅ All pages navigate without errors
- ✅ Charts render properly with data
- ✅ Drift simulation works smoothly
- ✅ Model predictions generate correctly
- ✅ No error messages in browser console

---

## 🆘 Getting Help

### Resources
- **Streamlit Docs**: https://docs.streamlit.io
- **Community Forum**: https://discuss.streamlit.io
- **GitHub Issues**: Create issues in your repository

### Support Contacts
- **Technical Issues**: Check project documentation
- **Deployment Problems**: Streamlit Community Cloud support
- **Feature Requests**: Create GitHub issues

---

## 🎉 Congratulations!

Once deployed, your AI Monitoring Dashboard will be accessible worldwide at:
```
https://your-app-name.streamlit.app
```

Share this URL with your team to start monitoring AI models and detecting data drift in real-time!

**Happy Deploying!** 🚀📊🌐