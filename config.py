# Configuration settings for the AI Monitoring application
import os

# Data paths
DATA_PATH = "data/customer_churn.csv"
MODEL_PATH = "models/"
REPORTS_PATH = "reports/"

# Model configuration
RANDOM_STATE = 42
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.2

# Drift detection thresholds
DRIFT_THRESHOLD = 0.1
PREDICTION_DRIFT_THRESHOLD = 0.05

# Streamlit configuration
PAGE_TITLE = "AI Monitoring & Data Drift Detection"
PAGE_ICON = "📊"

# Create directories if they don't exist
os.makedirs(MODEL_PATH, exist_ok=True)
os.makedirs(REPORTS_PATH, exist_ok=True)