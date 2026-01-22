# Machine learning model training and evaluation
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib
import os
import config

class ModelTrainer:
    """Handles model training and evaluation for customer churn prediction."""
    
    def __init__(self):
        self.models = {
            'random_forest': RandomForestClassifier(
                n_estimators=100, 
                random_state=config.RANDOM_STATE,
                max_depth=10
            ),
            'logistic_regression': LogisticRegression(
                random_state=config.RANDOM_STATE,
                max_iter=1000
            )
        }
        self.trained_models = {}
        
    def train_models(self, X_train, y_train):
        """Train multiple models and store them."""
        for name, model in self.models.items():
            print(f"Training {name}...")
            model.fit(X_train, y_train)
            self.trained_models[name] = model
            
            # Save the trained model
            model_path = os.path.join(config.MODEL_PATH, f"{name}.joblib")
            joblib.dump(model, model_path)
            print(f"Model saved to {model_path}")
    
    def evaluate_models(self, X_val, y_val):
        """Evaluate all trained models on validation set."""
        results = {}
        
        for name, model in self.trained_models.items():
            y_pred = model.predict(X_val)
            y_pred_proba = model.predict_proba(X_val)[:, 1]
            
            results[name] = {
                'accuracy': accuracy_score(y_val, y_pred),
                'precision': precision_score(y_val, y_pred),
                'recall': recall_score(y_val, y_pred),
                'f1_score': f1_score(y_val, y_pred),
                'roc_auc': roc_auc_score(y_val, y_pred_proba)
            }
            
        return results
    
    def get_best_model(self, results, metric='f1_score'):
        """Get the best performing model based on specified metric."""
        best_model_name = max(results.keys(), key=lambda x: results[x][metric])
        return best_model_name, self.trained_models[best_model_name]
    
    def load_model(self, model_name):
        """Load a saved model."""
        model_path = os.path.join(config.MODEL_PATH, f"{model_name}.joblib")
        if os.path.exists(model_path):
            return joblib.load(model_path)
        else:
            raise FileNotFoundError(f"Model {model_name} not found at {model_path}")
    
    def predict(self, model, X):
        """Make predictions using the specified model."""
        predictions = model.predict(X)
        probabilities = model.predict_proba(X)
        return predictions, probabilities