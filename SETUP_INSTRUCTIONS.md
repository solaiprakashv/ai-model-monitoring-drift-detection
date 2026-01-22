# 🚀 Quick Setup Instructions

## ⚡ 5-Minute Setup Guide

### Step 1: Install Python Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Test the Setup
```bash
python test_dashboard.py
```
**Expected Output**: `🎉 Dashboard should work correctly!`

### Step 3: Launch Dashboard
```bash
streamlit run simple_evidently_dashboard.py
```

### Step 4: Open Browser
Navigate to: **http://localhost:8501**

---

## 📋 Detailed Setup Instructions

### Prerequisites Check
```bash
# Check Python version (3.8+ required)
python --version

# Check pip is available
pip --version
```

### Installation Steps

#### 1. Create Virtual Environment (Recommended)
```bash
# Create environment
python -m venv ai_env

# Activate environment
# Windows:
ai_env\Scripts\activate
# macOS/Linux:
source ai_env/bin/activate
```

#### 2. Install Dependencies
```bash
# Install all packages
pip install -r requirements.txt

# Verify key packages
python -c "import streamlit, pandas, sklearn; print('✅ All packages installed')"
```

#### 3. Prepare Data and Models
```bash
# Check data file exists
python -c "import os; print('✅ Data file exists' if os.path.exists('data/customer_churn.csv') else '❌ Data file missing')"

# Train models (if needed)
python train_model.py

# Verify models exist
python -c "import os; print('✅ Models ready' if os.path.exists('models') else '❌ Run train_model.py first')"
```

#### 4. Test Components
```bash
# Run comprehensive test
python test_dashboard.py

# Expected: 6/7 tests should pass (85%+)
```

#### 5. Launch Dashboard
```bash
# Option 1: Recommended dashboard
streamlit run simple_evidently_dashboard.py

# Option 2: Interactive launcher
python launch_dashboard.py

# Option 3: Full-featured dashboard
streamlit run streamlit_dashboard.py
```

---

## 🔧 Troubleshooting Common Issues

### Issue 1: Package Installation Fails
```bash
# Solution: Upgrade pip first
pip install --upgrade pip
pip install -r requirements.txt
```

### Issue 2: "Module not found" Error
```bash
# Solution: Check virtual environment is activated
# Windows:
ai_env\Scripts\activate
# macOS/Linux:
source ai_env/bin/activate

# Then reinstall
pip install -r requirements.txt
```

### Issue 3: Dashboard Won't Start
```bash
# Solution: Try different port
streamlit run simple_evidently_dashboard.py --server.port 8502

# Or check if port is in use
netstat -an | findstr 8501
```

### Issue 4: Data Loading Errors
```bash
# Solution: Verify data file
ls data/customer_churn.csv

# Test data loading
python data_preparation.py
```

### Issue 5: Models Not Found
```bash
# Solution: Train models first
python train_model.py

# Verify models created
ls models/
```

---

## 🌐 Streamlit Cloud Deployment

### Quick Deploy Steps
1. **Push to GitHub**: Commit all files to a GitHub repository
2. **Go to**: https://share.streamlit.io
3. **Connect**: Link your GitHub account
4. **Deploy**: Select repository and `simple_evidently_dashboard.py`
5. **Wait**: Deployment takes 2-5 minutes
6. **Access**: Your app will be at `https://your-app.streamlit.app`

### Required Files for Cloud Deployment
- ✅ `requirements.txt`
- ✅ `simple_evidently_dashboard.py`
- ✅ `data/customer_churn.csv`
- ✅ `data_preparation.py`
- ✅ `model_utils.py`
- ✅ `drift_analysis.py`

---

## ✅ Verification Checklist

After setup, verify these work:

### Dashboard Pages
- [ ] 🏠 Overview page loads with metrics
- [ ] 📊 Data Analysis shows charts
- [ ] 🔍 Drift Detection simulates drift
- [ ] 🤖 Model Performance displays metrics
- [ ] 🔮 Predictions generates results

### Key Features
- [ ] Drift simulation slider works
- [ ] Charts are interactive (zoom/pan)
- [ ] Model predictions update in real-time
- [ ] No error messages in browser console
- [ ] Page navigation is smooth

### Performance
- [ ] Dashboard loads in < 10 seconds
- [ ] Charts render without lag
- [ ] Memory usage stays reasonable
- [ ] No crashes during use

---

## 📊 Expected Results

### Test Dashboard Output
```
📊 Overall: 6/7 tests passed (85.7%)
🎉 Dashboard should work correctly!
```

### Dashboard Metrics
- **Dataset**: 7,043 customers, 19 features
- **Models**: 2 trained (Logistic Regression + Random Forest)
- **Performance**: 80.6% accuracy, 61.1% F1-score
- **Features**: Drift detection, model monitoring, predictions

### Browser Access
- **URL**: http://localhost:8501
- **Load Time**: < 5 seconds
- **Compatibility**: Chrome, Firefox, Safari, Edge

---

## 🎯 Next Steps After Setup

1. **Explore Dashboard**: Navigate through all pages
2. **Test Drift Detection**: Use the simulation slider
3. **Try Predictions**: Generate sample predictions
4. **Read Documentation**: Check DASHBOARD_README.md
5. **Deploy to Cloud**: Follow DEPLOYMENT_GUIDE.md

---

## 🆘 Need Help?

### Quick Fixes
```bash
# Reset everything
pip uninstall -r requirements.txt -y
pip install -r requirements.txt
python test_dashboard.py

# Clear Streamlit cache
streamlit cache clear

# Restart with clean slate
deactivate  # if using virtual env
# Reactivate and try again
```

### Get Support
- **Check**: `test_dashboard.py` output for specific issues
- **Review**: Error messages in terminal
- **Verify**: All files exist in correct locations
- **Test**: Individual components (data loading, model training)

---

## 🎉 Success!

When everything works, you'll see:
- ✅ Dashboard loads at http://localhost:8501
- ✅ All pages navigate smoothly
- ✅ Charts display data correctly
- ✅ Drift simulation responds to controls
- ✅ Model predictions generate successfully

**You're ready to monitor AI models and detect data drift!** 📊🔍🚀