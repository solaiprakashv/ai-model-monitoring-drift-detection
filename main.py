# Main entry point for the AI Monitoring application
import os
import sys
from data_loader import DataLoader
from model_trainer import ModelTrainer
from drift_detector import DriftDetector
from utils import simulate_data_drift
import config

def main():
    """Main function to demonstrate the AI monitoring pipeline."""
    print("🚀 AI Monitoring & Data Drift Detection Pipeline")
    print("=" * 50)
    
    # Initialize components
    data_loader = DataLoader()
    model_trainer = ModelTrainer()
    
    # Load and preprocess data
    print("📊 Loading and preprocessing data...")
    raw_data = data_loader.load_data()
    processed_data = data_loader.preprocess_data(raw_data)
    
    print(f"Data shape: {processed_data.shape}")
    print(f"Features: {list(processed_data.columns)}")
    
    # Split data
    print("\n🔄 Splitting data...")
    X_train, X_val, X_test, y_train, y_val, y_test = data_loader.split_data(processed_data)
    
    print(f"Training set: {X_train.shape}")
    print(f"Validation set: {X_val.shape}")
    print(f"Test set: {X_test.shape}")
    
    # Scale features
    print("\n⚖️ Scaling features...")
    X_train_scaled, X_val_scaled, X_test_scaled = data_loader.scale_features(
        X_train, X_val, X_test
    )
    
    # Train models
    print("\n🤖 Training models...")
    model_trainer.train_models(X_train_scaled, y_train)
    
    # Evaluate models
    print("\n📈 Evaluating models...")
    results = model_trainer.evaluate_models(X_val_scaled, y_val)
    
    for model_name, metrics in results.items():
        print(f"\n{model_name.upper()}:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.4f}")
    
    # Get best model
    best_model_name, best_model = model_trainer.get_best_model(results)
    print(f"\n🏆 Best model: {best_model_name}")
    
    # Drift detection demonstration
    print("\n🔍 Demonstrating drift detection...")
    
    # Create reference and current datasets
    reference_data = processed_data.sample(n=1000, random_state=42)
    current_data = simulate_data_drift(reference_data, drift_intensity=0.2)
    
    # Initialize drift detector
    feature_columns = [col for col in processed_data.columns if col != 'Churn']
    drift_detector = DriftDetector(feature_columns)
    
    # Detect data drift
    drift_results = drift_detector.detect_data_drift(reference_data, current_data)
    
    print(f"Dataset drift detected: {drift_results['dataset_drift']}")
    print(f"Drift share: {drift_results['drift_share']:.2%}")
    print(f"Number of drifted columns: {drift_results['number_of_drifted_columns']}")
    
    print(f"\n📋 Reports saved to: {config.REPORTS_PATH}")
    print(f"📋 Models saved to: {config.MODEL_PATH}")
    
    print("\n✅ Pipeline completed successfully!")
    print("\n🌐 To run the web dashboard, execute:")
    print("   streamlit run dashboard.py")

if __name__ == "__main__":
    main()