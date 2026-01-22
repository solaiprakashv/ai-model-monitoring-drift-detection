# Simple script to load trained model and make predictions
import pandas as pd
import numpy as np
import joblib
import os
from data_preparation import load_and_prepare_churn_data

def load_best_model(models_dir="models"):
    """
    Load the best trained model and scaler.
    
    Args:
        models_dir (str): Directory containing saved models
        
    Returns:
        tuple: (model, scaler)
    """
    model_path = os.path.join(models_dir, "best_model_model.joblib")
    scaler_path = os.path.join(models_dir, "best_model_scaler.joblib")
    
    if os.path.exists(model_path) and os.path.exists(scaler_path):
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        print("✅ Best model and scaler loaded successfully!")
        return model, scaler
    else:
        raise FileNotFoundError("Best model files not found. Please train the model first.")

def predict_churn_probability(model, scaler, customer_data):
    """
    Predict churn probability for customer data.
    
    Args:
        model: Trained sklearn model
        scaler: Fitted StandardScaler
        customer_data (pd.DataFrame): Customer features (without 'Churn' column)
        
    Returns:
        tuple: (predictions, probabilities)
    """
    # Scale the features
    customer_data_scaled = scaler.transform(customer_data)
    
    # Make predictions
    predictions = model.predict(customer_data_scaled)
    probabilities = model.predict_proba(customer_data_scaled)
    
    return predictions, probabilities

def interpret_predictions(predictions, probabilities, customer_ids=None):
    """
    Interpret and display prediction results.
    
    Args:
        predictions: Binary predictions (0=No Churn, 1=Churn)
        probabilities: Prediction probabilities
        customer_ids: Optional customer IDs for display
    """
    print("\n" + "="*60)
    print("CHURN PREDICTION RESULTS")
    print("="*60)
    
    for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
        customer_id = customer_ids[i] if customer_ids else f"Customer_{i+1}"
        churn_prob = prob[1]  # Probability of churn (class 1)
        
        status = "WILL CHURN" if pred == 1 else "WILL STAY"
        risk_level = "HIGH" if churn_prob > 0.7 else "MEDIUM" if churn_prob > 0.3 else "LOW"
        
        print(f"{customer_id}:")
        print(f"  Prediction: {status}")
        print(f"  Churn Probability: {churn_prob:.3f}")
        print(f"  Risk Level: {risk_level}")
        print("-" * 40)

def main():
    """
    Main function to demonstrate churn prediction.
    """
    print("🔮 Customer Churn Prediction System")
    print("="*50)
    
    try:
        # Load the trained model
        model, scaler = load_best_model()
        
        # Load some sample data for prediction
        print("Loading sample customer data...")
        reference_data, current_data, _ = load_and_prepare_churn_data()
        
        # Use first 10 customers from current data as examples
        sample_customers = current_data.drop('Churn', axis=1).head(10)
        actual_churn = current_data['Churn'].head(10)
        
        print(f"Making predictions for {len(sample_customers)} customers...")
        
        # Make predictions
        predictions, probabilities = predict_churn_probability(
            model, scaler, sample_customers
        )
        
        # Create customer IDs for display
        customer_ids = [f"Customer_{i+1:03d}" for i in range(len(sample_customers))]
        
        # Display results
        interpret_predictions(predictions, probabilities, customer_ids)
        
        # Show accuracy on this sample
        correct_predictions = (predictions == actual_churn.values).sum()
        accuracy = correct_predictions / len(predictions)
        
        print(f"\nSample Accuracy: {accuracy:.3f} ({correct_predictions}/{len(predictions)} correct)")
        
        # Show feature importance (if Random Forest) or coefficients (if Logistic Regression)
        print(f"\nModel Type: {type(model).__name__}")
        
        if hasattr(model, 'feature_importances_'):
            # Random Forest
            feature_names = sample_customers.columns
            importances = model.feature_importances_
            
            print("\nTop 5 Most Important Features:")
            feature_importance = list(zip(feature_names, importances))
            feature_importance.sort(key=lambda x: x[1], reverse=True)
            
            for feature, importance in feature_importance[:5]:
                print(f"  {feature}: {importance:.4f}")
                
        elif hasattr(model, 'coef_'):
            # Logistic Regression
            feature_names = sample_customers.columns
            coefficients = model.coef_[0]
            
            print("\nTop 5 Features with Highest Impact:")
            feature_coef = list(zip(feature_names, np.abs(coefficients)))
            feature_coef.sort(key=lambda x: x[1], reverse=True)
            
            for feature, coef in feature_coef[:5]:
                print(f"  {feature}: {coef:.4f}")
        
        print("\n✅ Churn prediction completed successfully!")
        
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        print("Please run 'python train_model.py' first to train the models.")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")

if __name__ == "__main__":
    main()