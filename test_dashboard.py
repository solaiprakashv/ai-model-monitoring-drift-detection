# Test script to verify dashboard components
import pandas as pd
import numpy as np
import os
import sys

def test_data_loading():
    """Test data loading functionality."""
    print("🔍 Testing data loading...")
    
    try:
        from data_preparation import load_and_prepare_churn_data
        reference_data, current_data, encoders = load_and_prepare_churn_data()
        
        print(f"✅ Data loaded successfully")
        print(f"   Reference: {reference_data.shape}")
        print(f"   Current: {current_data.shape}")
        print(f"   Encoders: {len(encoders)}")
        
        return True, (reference_data, current_data, encoders)
        
    except Exception as e:
        print(f"❌ Data loading failed: {str(e)}")
        return False, None

def test_model_loading():
    """Test model loading functionality."""
    print("\n🤖 Testing model loading...")
    
    try:
        from model_utils import ChurnModelTrainer
        trainer = ChurnModelTrainer()
        trainer.load_models()
        
        print(f"✅ Models loaded successfully")
        print(f"   Available models: {list(trainer.models.keys())}")
        
        return True, trainer
        
    except Exception as e:
        print(f"❌ Model loading failed: {str(e)}")
        return False, None

def test_predictions(trainer, data):
    """Test prediction functionality."""
    print("\n🔮 Testing predictions...")
    
    if trainer is None or data is None:
        print("❌ Cannot test predictions - dependencies failed")
        return False
    
    try:
        reference_data, current_data, _ = data
        sample_data = current_data.drop('Churn', axis=1).head(3)
        
        predictions, probabilities = trainer.predict(sample_data)
        
        print(f"✅ Predictions generated successfully")
        print(f"   Sample predictions: {predictions}")
        print(f"   Sample probabilities: {[f'{p[1]:.3f}' for p in probabilities]}")
        
        return True
        
    except Exception as e:
        print(f"❌ Prediction test failed: {str(e)}")
        return False

def test_drift_analysis(data):
    """Test drift analysis functionality."""
    print("\n📊 Testing drift analysis...")
    
    if data is None:
        print("❌ Cannot test drift analysis - data loading failed")
        return False
    
    try:
        from drift_analysis import analyze_all_features
        from data_preparation import simulate_drift_in_current_data
        
        reference_data, current_data, _ = data
        
        # Simulate some drift
        drifted_data = simulate_drift_in_current_data(current_data, drift_intensity=0.1)
        
        # Analyze drift
        drift_results = analyze_all_features(reference_data, drifted_data)
        
        drifted_features = drift_results['drift_detected'].sum()
        total_features = len(drift_results)
        
        print(f"✅ Drift analysis completed successfully")
        print(f"   Total features: {total_features}")
        print(f"   Drifted features: {drifted_features}")
        print(f"   Drift percentage: {(drifted_features/total_features)*100:.1f}%")
        
        return True
        
    except Exception as e:
        print(f"❌ Drift analysis test failed: {str(e)}")
        return False

def test_streamlit_imports():
    """Test Streamlit and related imports."""
    print("\n🌐 Testing Streamlit imports...")
    
    try:
        import streamlit as st
        import plotly.express as px
        import plotly.graph_objects as go
        
        print(f"✅ Streamlit imports successful")
        print(f"   Streamlit version: {st.__version__}")
        
        return True
        
    except Exception as e:
        print(f"❌ Streamlit import failed: {str(e)}")
        return False

def test_evidently_imports():
    """Test Evidently AI imports."""
    print("\n🔍 Testing Evidently AI imports...")
    
    try:
        from evidently import ColumnMapping
        from evidently.report import Report
        from evidently.metrics import DatasetDriftMetric
        
        print(f"✅ Evidently AI imports successful")
        
        return True
        
    except Exception as e:
        print(f"❌ Evidently AI import failed: {str(e)}")
        print(f"   Note: This is optional for basic dashboard")
        return False

def check_file_structure():
    """Check if all required files exist."""
    print("\n📁 Checking file structure...")
    
    required_files = [
        'data/customer_churn.csv',
        'streamlit_dashboard.py',
        'evidently_dashboard.py',
        'data_preparation.py',
        'model_utils.py'
    ]
    
    optional_files = [
        'models/logistic_regression_model.joblib',
        'models/random_forest_model.joblib',
        'models/scaler.joblib'
    ]
    
    all_good = True
    
    for file in required_files:
        if os.path.exists(file):
            print(f"✅ {file}")
        else:
            print(f"❌ {file} (REQUIRED)")
            all_good = False
    
    print(f"\nOptional files:")
    for file in optional_files:
        if os.path.exists(file):
            print(f"✅ {file}")
        else:
            print(f"⚠️ {file} (run train_model.py to create)")
    
    return all_good

def main():
    """Run all tests."""
    print("🧪 AI MONITORING DASHBOARD - COMPONENT TESTS")
    print("=" * 50)
    
    # Check file structure
    files_ok = check_file_structure()
    
    # Test imports
    streamlit_ok = test_streamlit_imports()
    evidently_ok = test_evidently_imports()
    
    # Test data pipeline
    data_ok, data = test_data_loading()
    
    # Test model pipeline
    model_ok, trainer = test_model_loading()
    
    # Test predictions
    pred_ok = test_predictions(trainer, data)
    
    # Test drift analysis
    drift_ok = test_drift_analysis(data)
    
    # Summary
    print("\n" + "=" * 50)
    print("📋 TEST SUMMARY")
    print("=" * 50)
    
    tests = [
        ("File Structure", files_ok),
        ("Streamlit Imports", streamlit_ok),
        ("Evidently Imports", evidently_ok),
        ("Data Loading", data_ok),
        ("Model Loading", model_ok),
        ("Predictions", pred_ok),
        ("Drift Analysis", drift_ok)
    ]
    
    passed = sum(1 for _, result in tests if result)
    total = len(tests)
    
    for test_name, result in tests:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name:20} {status}")
    
    print(f"\n📊 Overall: {passed}/{total} tests passed ({passed/total*100:.1f}%)")
    
    if passed >= 5:  # Allow some optional failures
        print("🎉 Dashboard should work correctly!")
        print("\n🚀 To launch dashboard:")
        print("   python launch_dashboard.py")
        print("   OR")
        print("   python -m streamlit run streamlit_dashboard.py")
    else:
        print("⚠️ Some critical components failed. Please fix issues before launching dashboard.")
    
    return passed >= 5

if __name__ == "__main__":
    main()