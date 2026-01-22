# Simple model training script for customer churn prediction
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, classification_report, confusion_matrix
)
import joblib
import os
from data_preparation import load_and_prepare_churn_data

def prepare_training_data(reference_data, test_size=0.2, random_state=42):
    """
    Prepare the reference data for model training.
    
    Args:
        reference_data (pd.DataFrame): Reference dataset
        test_size (float): Proportion for test split
        random_state (int): Random state for reproducibility
        
    Returns:
        tuple: (X_train, X_test, y_train, y_test, scaler)
    """
    print("Preparing training data...")
    
    # Separate features and target
    X = reference_data.drop('Churn', axis=1)
    y = reference_data['Churn']
    
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    print(f"Target distribution: {y.value_counts().to_dict()}")
    
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    
    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("Features scaled using StandardScaler")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

def train_logistic_regression(X_train, y_train, random_state=42):
    """
    Train a Logistic Regression model.
    
    Args:
        X_train: Training features
        y_train: Training target
        random_state (int): Random state for reproducibility
        
    Returns:
        sklearn model: Trained Logistic Regression model
    """
    print("\nTraining Logistic Regression model...")
    
    # Initialize and train the model
    lr_model = LogisticRegression(
        random_state=random_state,
        max_iter=1000,
        solver='liblinear'
    )
    
    lr_model.fit(X_train, y_train)
    print("Logistic Regression training completed")
    
    return lr_model

def train_random_forest(X_train, y_train, random_state=42):
    """
    Train a Random Forest model.
    
    Args:
        X_train: Training features
        y_train: Training target
        random_state (int): Random state for reproducibility
        
    Returns:
        sklearn model: Trained Random Forest model
    """
    print("\nTraining Random Forest model...")
    
    # Initialize and train the model
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=random_state,
        n_jobs=-1
    )
    
    rf_model.fit(X_train, y_train)
    print("Random Forest training completed")
    
    return rf_model

def evaluate_model(model, X_test, y_test, model_name):
    """
    Evaluate a trained model and return metrics.
    
    Args:
        model: Trained sklearn model
        X_test: Test features
        y_test: Test target
        model_name (str): Name of the model for display
        
    Returns:
        dict: Dictionary containing evaluation metrics
    """
    print(f"\nEvaluating {model_name}...")
    
    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_pred_proba)
    }
    
    # Print results
    print(f"{model_name} Performance:")
    print("-" * 30)
    for metric, value in metrics.items():
        print(f"{metric.capitalize().replace('_', ' ')}: {value:.4f}")
    
    # Print classification report
    print(f"\nClassification Report for {model_name}:")
    print(classification_report(y_test, y_pred))
    
    # Print confusion matrix
    print(f"Confusion Matrix for {model_name}:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    return metrics

def save_model(model, scaler, model_name, models_dir="models"):
    """
    Save the trained model and scaler.
    
    Args:
        model: Trained sklearn model
        scaler: Fitted StandardScaler
        model_name (str): Name for saving the model
        models_dir (str): Directory to save models
        
    Returns:
        tuple: (model_path, scaler_path)
    """
    # Create models directory if it doesn't exist
    os.makedirs(models_dir, exist_ok=True)
    
    # Save model
    model_path = os.path.join(models_dir, f"{model_name}_model.joblib")
    joblib.dump(model, model_path)
    
    # Save scaler
    scaler_path = os.path.join(models_dir, f"{model_name}_scaler.joblib")
    joblib.dump(scaler, scaler_path)
    
    print(f"Model saved to: {model_path}")
    print(f"Scaler saved to: {scaler_path}")
    
    return model_path, scaler_path

def load_saved_model(model_name, models_dir="models"):
    """
    Load a saved model and scaler.
    
    Args:
        model_name (str): Name of the saved model
        models_dir (str): Directory containing saved models
        
    Returns:
        tuple: (model, scaler)
    """
    model_path = os.path.join(models_dir, f"{model_name}_model.joblib")
    scaler_path = os.path.join(models_dir, f"{model_name}_scaler.joblib")
    
    if os.path.exists(model_path) and os.path.exists(scaler_path):
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        print(f"Loaded {model_name} model and scaler")
        return model, scaler
    else:
        raise FileNotFoundError(f"Model files not found for {model_name}")

def compare_models(models_metrics):
    """
    Compare multiple models and identify the best one.
    
    Args:
        models_metrics (dict): Dictionary of model metrics
        
    Returns:
        str: Name of the best model
    """
    print("\n" + "="*50)
    print("MODEL COMPARISON")
    print("="*50)
    
    # Create comparison DataFrame
    comparison_df = pd.DataFrame(models_metrics).T
    print(comparison_df.round(4))
    
    # Find best model based on F1 score
    best_model = comparison_df['f1_score'].idxmax()
    best_f1 = comparison_df.loc[best_model, 'f1_score']
    
    print(f"\nBest Model: {best_model}")
    print(f"Best F1 Score: {best_f1:.4f}")
    
    return best_model

def main():
    """
    Main function to execute the model training pipeline.
    """
    print("="*60)
    print("CUSTOMER CHURN MODEL TRAINING PIPELINE")
    print("="*60)
    
    # Load and prepare data
    print("Loading reference dataset...")
    reference_data, _, _ = load_and_prepare_churn_data()
    
    # Prepare training data
    X_train, X_test, y_train, y_test, scaler = prepare_training_data(reference_data)
    
    # Train models
    models = {}
    models_metrics = {}
    
    # Train Logistic Regression
    lr_model = train_logistic_regression(X_train, y_train)
    models['logistic_regression'] = lr_model
    models_metrics['logistic_regression'] = evaluate_model(
        lr_model, X_test, y_test, "Logistic Regression"
    )
    
    # Train Random Forest
    rf_model = train_random_forest(X_train, y_train)
    models['random_forest'] = rf_model
    models_metrics['random_forest'] = evaluate_model(
        rf_model, X_test, y_test, "Random Forest"
    )
    
    # Compare models
    best_model_name = compare_models(models_metrics)
    best_model = models[best_model_name]
    
    # Save all models
    print(f"\nSaving trained models...")
    for model_name, model in models.items():
        save_model(model, scaler, model_name)
    
    # Save best model with special name
    save_model(best_model, scaler, "best_model")
    
    print(f"\n✅ Model training completed successfully!")
    print(f"Best model: {best_model_name}")
    print(f"All models saved to 'models/' directory")
    
    return models, scaler, models_metrics, best_model_name

if __name__ == "__main__":
    models, scaler, metrics, best_model = main()