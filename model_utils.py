# Utility functions for model training and prediction
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib
import os

class ChurnModelTrainer:
    """
    Simple class for training and using customer churn prediction models.
    """
    
    def __init__(self):
        self.models = {}
        self.scaler = None
        self.is_trained = False
        
    def train(self, X_train, y_train):
        """
        Train both Logistic Regression and Random Forest models.
        
        Args:
            X_train: Training features
            y_train: Training target
        """
        print("Training models...")
        
        # Scale features
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # Train Logistic Regression
        self.models['logistic_regression'] = LogisticRegression(
            random_state=42, max_iter=1000, solver='liblinear'
        )
        self.models['logistic_regression'].fit(X_train_scaled, y_train)
        
        # Train Random Forest
        self.models['random_forest'] = RandomForestClassifier(
            n_estimators=100, max_depth=10, random_state=42, n_jobs=-1
        )
        self.models['random_forest'].fit(X_train_scaled, y_train)
        
        self.is_trained = True
        print("Models trained successfully!")
        
    def evaluate(self, X_test, y_test):
        """
        Evaluate all trained models.
        
        Args:
            X_test: Test features
            y_test: Test target
            
        Returns:
            dict: Evaluation metrics for each model
        """
        if not self.is_trained:
            raise ValueError("Models must be trained first!")
            
        X_test_scaled = self.scaler.transform(X_test)
        results = {}
        
        for name, model in self.models.items():
            y_pred = model.predict(X_test_scaled)
            y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
            
            results[name] = {
                'accuracy': accuracy_score(y_test, y_pred),
                'precision': precision_score(y_test, y_pred),
                'recall': recall_score(y_test, y_pred),
                'f1_score': f1_score(y_test, y_pred),
                'roc_auc': roc_auc_score(y_test, y_pred_proba)
            }
            
        return results
    
    def predict(self, X, model_name='logistic_regression'):
        """
        Make predictions using specified model.
        
        Args:
            X: Features to predict
            model_name (str): Name of model to use
            
        Returns:
            tuple: (predictions, probabilities)
        """
        if not self.is_trained:
            raise ValueError("Models must be trained first!")
            
        X_scaled = self.scaler.transform(X)
        model = self.models[model_name]
        
        predictions = model.predict(X_scaled)
        probabilities = model.predict_proba(X_scaled)
        
        return predictions, probabilities
    
    def save_models(self, models_dir="models"):
        """
        Save all trained models and scaler.
        
        Args:
            models_dir (str): Directory to save models
        """
        if not self.is_trained:
            raise ValueError("Models must be trained first!")
            
        os.makedirs(models_dir, exist_ok=True)
        
        # Save each model
        for name, model in self.models.items():
            model_path = os.path.join(models_dir, f"{name}_model.joblib")
            joblib.dump(model, model_path)
            print(f"Saved {name} to {model_path}")
        
        # Save scaler
        scaler_path = os.path.join(models_dir, "scaler.joblib")
        joblib.dump(self.scaler, scaler_path)
        print(f"Saved scaler to {scaler_path}")
    
    def load_models(self, models_dir="models"):
        """
        Load saved models and scaler.
        
        Args:
            models_dir (str): Directory containing saved models
        """
        # Load scaler
        scaler_path = os.path.join(models_dir, "scaler.joblib")
        if os.path.exists(scaler_path):
            self.scaler = joblib.load(scaler_path)
        
        # Load models
        model_files = {
            'logistic_regression': 'logistic_regression_model.joblib',
            'random_forest': 'random_forest_model.joblib'
        }
        
        for name, filename in model_files.items():
            model_path = os.path.join(models_dir, filename)
            if os.path.exists(model_path):
                self.models[name] = joblib.load(model_path)
                print(f"Loaded {name} from {model_path}")
        
        if self.models and self.scaler:
            self.is_trained = True
            print("All models loaded successfully!")

def quick_train_and_evaluate(reference_data):
    """
    Quick function to train and evaluate models on reference data.
    
    Args:
        reference_data (pd.DataFrame): Reference dataset with 'Churn' column
        
    Returns:
        tuple: (trainer, evaluation_results)
    """
    from sklearn.model_selection import train_test_split
    
    # Prepare data
    X = reference_data.drop('Churn', axis=1)
    y = reference_data['Churn']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Train models
    trainer = ChurnModelTrainer()
    trainer.train(X_train, y_train)
    
    # Evaluate models
    results = trainer.evaluate(X_test, y_test)
    
    # Print results
    print("\nModel Evaluation Results:")
    print("-" * 40)
    for model_name, metrics in results.items():
        print(f"\n{model_name.upper()}:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.4f}")
    
    return trainer, results

# Example usage
if __name__ == "__main__":
    from data_preparation import load_and_prepare_churn_data
    
    print("Loading data and training models...")
    
    # Load reference data
    reference_data, _, _ = load_and_prepare_churn_data()
    
    # Quick train and evaluate
    trainer, results = quick_train_and_evaluate(reference_data)
    
    # Save models
    trainer.save_models()
    
    # Test loading models
    print("\nTesting model loading...")
    new_trainer = ChurnModelTrainer()
    new_trainer.load_models()
    
    # Make a sample prediction
    sample_data = reference_data.drop('Churn', axis=1).head(5)
    predictions, probabilities = new_trainer.predict(sample_data)
    
    print(f"\nSample predictions: {predictions}")
    print(f"Churn probabilities: {probabilities[:, 1]}")
    
    print("\n✅ Model utilities demonstration completed!")