# Project Status Checker - Verify all components are working
import os
import pandas as pd
import joblib
from datetime import datetime

def check_data_files():
    """Check if all data files exist and are accessible."""
    print("📊 DATA FILES STATUS")
    print("-" * 30)
    
    data_files = {
        'Original Dataset': 'data/customer_churn.csv',
        'Prepared Reference': 'prepared_data/reference_data.csv',
        'Prepared Current': 'prepared_data/current_data.csv',
        'Full Encoded': 'prepared_data/full_encoded_data.csv'
    }
    
    status = {}
    for name, path in data_files.items():
        if os.path.exists(path):
            try:
                df = pd.read_csv(path)
                status[name] = f"✅ {df.shape} - OK"
            except Exception as e:
                status[name] = f"❌ Error reading: {str(e)}"
        else:
            status[name] = "❌ File not found"
    
    for name, stat in status.items():
        print(f"  {name}: {stat}")
    
    return status

def check_model_files():
    """Check if all model files exist and are loadable."""
    print("\n🤖 MODEL FILES STATUS")
    print("-" * 30)
    
    model_files = {
        'Logistic Regression Model': 'models/logistic_regression_model.joblib',
        'Logistic Regression Scaler': 'models/logistic_regression_scaler.joblib',
        'Random Forest Model': 'models/random_forest_model.joblib',
        'Random Forest Scaler': 'models/random_forest_scaler.joblib',
        'Best Model': 'models/best_model_model.joblib',
        'Best Model Scaler': 'models/best_model_scaler.joblib',
        'Utility Scaler': 'models/scaler.joblib'
    }
    
    status = {}
    for name, path in model_files.items():
        if os.path.exists(path):
            try:
                model = joblib.load(path)
                file_size = os.path.getsize(path) / 1024  # KB
                status[name] = f"✅ {file_size:.1f}KB - OK"
            except Exception as e:
                status[name] = f"❌ Error loading: {str(e)}"
        else:
            status[name] = "❌ File not found"
    
    for name, stat in status.items():
        print(f"  {name}: {stat}")
    
    return status

def check_code_files():
    """Check if all Python files exist."""
    print("\n📝 CODE FILES STATUS")
    print("-" * 30)
    
    code_files = {
        'Data Preparation': 'data_preparation.py',
        'Model Training': 'train_model.py',
        'Model Utils': 'model_utils.py',
        'Drift Analysis': 'drift_analysis.py',
        'Dashboard': 'dashboard.py',
        'Prediction Script': 'predict_churn.py',
        'Complete Pipeline': 'run_complete_pipeline.py',
        'Requirements': 'requirements.txt'
    }
    
    status = {}
    for name, path in code_files.items():
        if os.path.exists(path):
            file_size = os.path.getsize(path) / 1024  # KB
            status[name] = f"✅ {file_size:.1f}KB - OK"
        else:
            status[name] = "❌ File not found"
    
    for name, stat in status.items():
        print(f"  {name}: {stat}")
    
    return status

def check_directories():
    """Check if all required directories exist."""
    print("\n📁 DIRECTORY STRUCTURE")
    print("-" * 30)
    
    directories = ['data', 'models', 'prepared_data', 'reports']
    
    for directory in directories:
        if os.path.exists(directory):
            file_count = len([f for f in os.listdir(directory) if os.path.isfile(os.path.join(directory, f))])
            print(f"  ✅ {directory}/ ({file_count} files)")
        else:
            print(f"  ❌ {directory}/ (missing)")

def test_functionality():
    """Test key functionality."""
    print("\n🧪 FUNCTIONALITY TESTS")
    print("-" * 30)
    
    tests = {}
    
    # Test 1: Data loading
    try:
        from data_preparation import load_and_prepare_churn_data
        ref_data, curr_data, encoders = load_and_prepare_churn_data()
        tests['Data Loading'] = f"✅ Loaded {len(ref_data)} + {len(curr_data)} records"
    except Exception as e:
        tests['Data Loading'] = f"❌ Error: {str(e)[:50]}..."
    
    # Test 2: Model loading
    try:
        from model_utils import ChurnModelTrainer
        trainer = ChurnModelTrainer()
        trainer.load_models()
        tests['Model Loading'] = "✅ Models loaded successfully"
    except Exception as e:
        tests['Model Loading'] = f"❌ Error: {str(e)[:50]}..."
    
    # Test 3: Prediction
    try:
        if 'trainer' in locals() and 'ref_data' in locals():
            sample = ref_data.drop('Churn', axis=1).head(1)
            pred, prob = trainer.predict(sample)
            tests['Prediction'] = f"✅ Prediction: {pred[0]}, Prob: {prob[0][1]:.3f}"
        else:
            tests['Prediction'] = "❌ Dependencies failed"
    except Exception as e:
        tests['Prediction'] = f"❌ Error: {str(e)[:50]}..."
    
    for test_name, result in tests.items():
        print(f"  {test_name}: {result}")
    
    return tests

def generate_summary():
    """Generate overall project summary."""
    print("\n" + "="*60)
    print("📋 PROJECT SUMMARY")
    print("="*60)
    
    # Count files
    total_files = 0
    for root, dirs, files in os.walk('.'):
        if not any(skip in root for skip in ['.git', '__pycache__', '.pytest_cache']):
            total_files += len([f for f in files if f.endswith(('.py', '.csv', '.joblib', '.txt', '.md'))])
    
    print(f"📊 Total Project Files: {total_files}")
    print(f"📅 Status Check Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Key metrics
    if os.path.exists('data/customer_churn.csv'):
        df = pd.read_csv('data/customer_churn.csv')
        print(f"📈 Dataset Size: {len(df):,} customers, {len(df.columns)} features")
    
    if os.path.exists('models'):
        model_count = len([f for f in os.listdir('models') if f.endswith('.joblib')])
        print(f"🤖 Trained Models: {model_count} files")
    
    print(f"\n🚀 READY TO USE:")
    print(f"  • Data pipeline: python data_preparation.py")
    print(f"  • Model training: python train_model.py")
    print(f"  • Drift detection: python drift_analysis.py")
    print(f"  • Make predictions: python predict_churn.py")
    print(f"  • Full pipeline: python run_complete_pipeline.py")
    print(f"  • Web dashboard: streamlit run dashboard.py")

def main():
    """Run complete project status check."""
    print("🔍 AI MONITORING PROJECT - STATUS CHECK")
    print("="*50)
    
    # Check all components
    data_status = check_data_files()
    model_status = check_model_files()
    code_status = check_code_files()
    check_directories()
    test_results = test_functionality()
    
    # Generate summary
    generate_summary()
    
    # Overall health check
    all_checks = list(data_status.values()) + list(model_status.values()) + list(code_status.values()) + list(test_results.values())
    success_count = sum(1 for check in all_checks if check.startswith('✅'))
    total_checks = len(all_checks)
    health_percentage = (success_count / total_checks) * 100
    
    print(f"\n🏥 PROJECT HEALTH: {health_percentage:.1f}% ({success_count}/{total_checks} checks passed)")
    
    if health_percentage >= 90:
        print("🎉 Project is in excellent condition!")
    elif health_percentage >= 75:
        print("👍 Project is in good condition!")
    elif health_percentage >= 50:
        print("⚠️ Project needs some attention.")
    else:
        print("🚨 Project requires significant fixes.")

if __name__ == "__main__":
    main()