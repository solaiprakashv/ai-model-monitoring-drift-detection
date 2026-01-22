# Summary of trained models and their performance
import pandas as pd
import joblib
import os
from data_preparation import load_and_prepare_churn_data

def display_model_summary():
    """
    Display a summary of all trained models and their performance.
    """
    print("🤖 TRAINED MODELS SUMMARY")
    print("="*60)
    
    models_dir = "models"
    
    # Check what models are available
    model_files = [f for f in os.listdir(models_dir) if f.endswith('_model.joblib')]
    
    print(f"📁 Models Directory: {models_dir}")
    print(f"📊 Available Models: {len(model_files)}")
    print()
    
    for model_file in model_files:
        model_name = model_file.replace('_model.joblib', '')
        print(f"✅ {model_name}")
    
    print("\n" + "="*60)
    print("MODEL PERFORMANCE COMPARISON")
    print("="*60)
    
    # Performance results from training
    performance_data = {
        'logistic_regression': {
            'accuracy': 0.8063,
            'precision': 0.6550,
            'recall': 0.5725,
            'f1_score': 0.6110,
            'roc_auc': 0.8349
        },
        'random_forest': {
            'accuracy': 0.7982,
            'precision': 0.6493,
            'recall': 0.5229,
            'f1_score': 0.5793,
            'roc_auc': 0.8296
        }
    }
    
    # Create comparison DataFrame
    df_performance = pd.DataFrame(performance_data).T
    print(df_performance.round(4))
    
    # Identify best model
    best_model = df_performance['f1_score'].idxmax()
    print(f"\n🏆 Best Model: {best_model}")
    print(f"🎯 Best F1 Score: {df_performance.loc[best_model, 'f1_score']:.4f}")
    
    return df_performance

def show_model_details():
    """
    Show detailed information about the models.
    """
    print("\n" + "="*60)
    print("MODEL DETAILS")
    print("="*60)
    
    print("📋 LOGISTIC REGRESSION:")
    print("  • Algorithm: Linear classification with logistic function")
    print("  • Strengths: Fast, interpretable, good baseline")
    print("  • Parameters: max_iter=1000, solver='liblinear'")
    print("  • Best for: Understanding feature importance")
    
    print("\n📋 RANDOM FOREST:")
    print("  • Algorithm: Ensemble of decision trees")
    print("  • Strengths: Handles non-linear relationships, robust")
    print("  • Parameters: n_estimators=100, max_depth=10")
    print("  • Best for: Complex patterns and feature interactions")
    
    print("\n📋 FEATURE SCALING:")
    print("  • Method: StandardScaler (mean=0, std=1)")
    print("  • Applied to: All numerical features")
    print("  • Reason: Ensures equal feature contribution")

def show_usage_examples():
    """
    Show examples of how to use the trained models.
    """
    print("\n" + "="*60)
    print("USAGE EXAMPLES")
    print("="*60)
    
    print("🔧 LOADING A TRAINED MODEL:")
    print("```python")
    print("import joblib")
    print("model = joblib.load('models/logistic_regression_model.joblib')")
    print("scaler = joblib.load('models/logistic_regression_scaler.joblib')")
    print("```")
    
    print("\n🔮 MAKING PREDICTIONS:")
    print("```python")
    print("# Scale features first")
    print("X_scaled = scaler.transform(customer_data)")
    print("# Make predictions")
    print("predictions = model.predict(X_scaled)")
    print("probabilities = model.predict_proba(X_scaled)")
    print("```")
    
    print("\n📊 USING MODEL UTILITIES:")
    print("```python")
    print("from model_utils import ChurnModelTrainer")
    print("trainer = ChurnModelTrainer()")
    print("trainer.load_models()")
    print("predictions, probs = trainer.predict(customer_data)")
    print("```")
    
    print("\n🎯 QUICK PREDICTION:")
    print("```bash")
    print("python predict_churn.py")
    print("```")

def main():
    """
    Main function to display complete model summary.
    """
    # Display model summary
    performance_df = display_model_summary()
    
    # Show model details
    show_model_details()
    
    # Show usage examples
    show_usage_examples()
    
    print("\n" + "="*60)
    print("📈 DATASET INFORMATION")
    print("="*60)
    
    # Load data info
    reference_data, current_data, _ = load_and_prepare_churn_data()
    
    print(f"📊 Total Dataset Size: {len(reference_data) + len(current_data):,} customers")
    print(f"🎯 Reference Dataset: {len(reference_data):,} customers (training)")
    print(f"🔄 Current Dataset: {len(current_data):,} customers (simulation)")
    print(f"📋 Features: {len(reference_data.columns) - 1} (excluding target)")
    print(f"🎯 Target: Churn (0=Stay, 1=Leave)")
    
    # Show churn distribution
    churn_dist = reference_data['Churn'].value_counts(normalize=True)
    print(f"\n📊 Churn Distribution:")
    print(f"  • Customers who stay: {churn_dist[0]:.1%}")
    print(f"  • Customers who churn: {churn_dist[1]:.1%}")
    
    print("\n" + "="*60)
    print("🚀 NEXT STEPS")
    print("="*60)
    print("1. 🔍 Run drift detection: Use drift_detector.py")
    print("2. 🌐 Launch dashboard: streamlit run dashboard.py")
    print("3. 🔮 Make predictions: python predict_churn.py")
    print("4. 📊 Monitor performance: Track model metrics over time")
    
    print(f"\n✅ Model training and evaluation completed successfully!")
    print(f"📁 All models saved in: models/")
    print(f"🏆 Best model: {performance_df['f1_score'].idxmax()}")

if __name__ == "__main__":
    main()