# Complete AI Monitoring Pipeline - End-to-End Execution
import os
import sys
from datetime import datetime
import pandas as pd

# Import all our modules
from data_preparation import load_and_prepare_churn_data, simulate_drift_in_current_data
from model_utils import ChurnModelTrainer, quick_train_and_evaluate
from drift_analysis import analyze_all_features, create_drift_summary_report

def create_project_summary():
    """
    Create a comprehensive project summary.
    """
    print("🚀 AI MONITORING & DRIFT DETECTION - COMPLETE PIPELINE")
    print("="*70)
    print(f"📅 Execution Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"📁 Project Directory: {os.getcwd()}")
    print()
    
    # Check file structure
    print("📋 PROJECT STRUCTURE:")
    key_files = [
        'data/customer_churn.csv',
        'data_preparation.py',
        'model_utils.py',
        'train_model.py',
        'drift_analysis.py',
        'dashboard.py',
        'requirements.txt'
    ]
    
    for file in key_files:
        status = "✅" if os.path.exists(file) else "❌"
        print(f"  {status} {file}")
    
    print()

def run_data_pipeline():
    """
    Execute the data loading and preparation pipeline.
    """
    print("📊 STEP 1: DATA PIPELINE")
    print("-" * 30)
    
    # Load and prepare data
    reference_data, current_data, encoders = load_and_prepare_churn_data()
    
    print(f"✅ Data loaded successfully")
    print(f"   Reference dataset: {reference_data.shape}")
    print(f"   Current dataset: {current_data.shape}")
    print(f"   Features encoded: {len(encoders)}")
    
    return reference_data, current_data, encoders

def run_model_pipeline(reference_data):
    """
    Execute the model training pipeline.
    """
    print("\n🤖 STEP 2: MODEL TRAINING")
    print("-" * 30)
    
    # Train models
    trainer, results = quick_train_and_evaluate(reference_data)
    
    # Save models
    trainer.save_models()
    
    # Find best model
    best_model = max(results.keys(), key=lambda x: results[x]['f1_score'])
    best_f1 = results[best_model]['f1_score']
    
    print(f"✅ Models trained successfully")
    print(f"   Best model: {best_model}")
    print(f"   Best F1 score: {best_f1:.4f}")
    print(f"   Models saved to: models/")
    
    return trainer, results, best_model

def run_drift_detection(reference_data, current_data):
    """
    Execute the drift detection pipeline.
    """
    print("\n🔍 STEP 3: DRIFT DETECTION")
    print("-" * 30)
    
    # Test different drift scenarios
    scenarios = [
        ("Baseline", current_data, 0.0),
        ("Light Drift", simulate_drift_in_current_data(current_data, 0.1), 0.1),
        ("Heavy Drift", simulate_drift_in_current_data(current_data, 0.25), 0.25)
    ]
    
    drift_summary = {}
    
    for scenario_name, scenario_data, intensity in scenarios:
        print(f"\n  📈 {scenario_name} (Intensity: {intensity:.0%})")
        
        # Analyze drift
        drift_results = analyze_all_features(reference_data, scenario_data)
        
        # Calculate summary metrics
        total_features = len(drift_results)
        drifted_features = drift_results['drift_detected'].sum()
        drift_percentage = (drifted_features / total_features) * 100
        
        drift_summary[scenario_name] = {
            'intensity': intensity,
            'total_features': total_features,
            'drifted_features': drifted_features,
            'drift_percentage': drift_percentage
        }
        
        print(f"     Features with drift: {drifted_features}/{total_features} ({drift_percentage:.1f}%)")
    
    print(f"\n✅ Drift detection completed")
    return drift_summary

def run_prediction_demo(trainer, current_data):
    """
    Demonstrate model predictions.
    """
    print("\n🔮 STEP 4: PREDICTION DEMO")
    print("-" * 30)
    
    # Select sample customers
    sample_size = 5
    sample_customers = current_data.drop('Churn', axis=1).head(sample_size)
    actual_churn = current_data['Churn'].head(sample_size)
    
    # Make predictions
    predictions, probabilities = trainer.predict(sample_customers)
    
    print(f"Sample predictions for {sample_size} customers:")
    for i in range(sample_size):
        pred_label = "CHURN" if predictions[i] == 1 else "STAY"
        actual_label = "CHURN" if actual_churn.iloc[i] == 1 else "STAY"
        churn_prob = probabilities[i][1]
        correct = "✅" if predictions[i] == actual_churn.iloc[i] else "❌"
        
        print(f"  Customer {i+1}: Predicted={pred_label}, Actual={actual_label}, Prob={churn_prob:.3f} {correct}")
    
    # Calculate accuracy
    accuracy = (predictions == actual_churn.values).mean()
    print(f"\n✅ Sample accuracy: {accuracy:.3f}")
    
    return accuracy

def create_final_report(data_info, model_results, drift_summary, prediction_accuracy):
    """
    Create a comprehensive final report.
    """
    print("\n" + "="*70)
    print("📋 FINAL EXECUTION REPORT")
    print("="*70)
    
    # Data summary
    ref_shape, curr_shape = data_info
    print(f"📊 DATA PIPELINE:")
    print(f"   Dataset size: {ref_shape[0] + curr_shape[0]:,} total customers")
    print(f"   Features: {ref_shape[1] - 1} (excluding target)")
    print(f"   Reference/Current split: {ref_shape[0]:,}/{curr_shape[0]:,}")
    
    # Model summary
    best_model = max(model_results.keys(), key=lambda x: model_results[x]['f1_score'])
    print(f"\n🤖 MODEL PIPELINE:")
    print(f"   Models trained: {len(model_results)}")
    print(f"   Best model: {best_model}")
    print(f"   Best F1 score: {model_results[best_model]['f1_score']:.4f}")
    print(f"   Best accuracy: {model_results[best_model]['accuracy']:.4f}")
    
    # Drift summary
    print(f"\n🔍 DRIFT DETECTION:")
    for scenario, metrics in drift_summary.items():
        print(f"   {scenario}: {metrics['drift_percentage']:.1f}% features drifted")
    
    # Prediction summary
    print(f"\n🔮 PREDICTION DEMO:")
    print(f"   Sample accuracy: {prediction_accuracy:.3f}")
    
    # Next steps
    print(f"\n🚀 NEXT STEPS:")
    print(f"   1. Launch dashboard: streamlit run dashboard.py")
    print(f"   2. Monitor in production: Use trained models for real-time prediction")
    print(f"   3. Set up alerts: Configure drift thresholds for monitoring")
    print(f"   4. Retrain schedule: Plan periodic model retraining")
    
    print(f"\n✅ PIPELINE EXECUTION COMPLETED SUCCESSFULLY!")

def main():
    """
    Execute the complete AI monitoring pipeline.
    """
    # Project summary
    create_project_summary()
    
    # Step 1: Data pipeline
    reference_data, current_data, encoders = run_data_pipeline()
    
    # Step 2: Model pipeline
    trainer, model_results, best_model = run_model_pipeline(reference_data)
    
    # Step 3: Drift detection
    drift_summary = run_drift_detection(reference_data, current_data)
    
    # Step 4: Prediction demo
    prediction_accuracy = run_prediction_demo(trainer, current_data)
    
    # Final report
    create_final_report(
        (reference_data.shape, current_data.shape),
        model_results,
        drift_summary,
        prediction_accuracy
    )

if __name__ == "__main__":
    main()