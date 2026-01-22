# Data loading and preprocessing utilities
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import config

class DataLoader:
    """Handles data loading and preprocessing for customer churn prediction."""
    
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        
    def load_data(self, file_path=None):
        """Load the customer churn dataset."""
        if file_path is None:
            file_path = config.DATA_PATH
        
        df = pd.read_csv(file_path)
        # Convert TotalCharges to numeric, handle empty strings
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        df['TotalCharges'].fillna(0, inplace=True)
        
        return df
    
    def preprocess_data(self, df):
        """Preprocess the data for model training."""
        # Create a copy to avoid modifying original data
        processed_df = df.copy()
        
        # Drop customerID as it's not useful for prediction
        if 'customerID' in processed_df.columns:
            processed_df = processed_df.drop('customerID', axis=1)
        
        # Encode categorical variables
        categorical_columns = processed_df.select_dtypes(include=['object']).columns
        categorical_columns = categorical_columns.drop('Churn')  # Don't encode target
        
        for col in categorical_columns:
            if col not in self.label_encoders:
                self.label_encoders[col] = LabelEncoder()
                processed_df[col] = self.label_encoders[col].fit_transform(processed_df[col])
            else:
                processed_df[col] = self.label_encoders[col].transform(processed_df[col])
        
        # Encode target variable
        if 'Churn' not in self.label_encoders:
            self.label_encoders['Churn'] = LabelEncoder()
            processed_df['Churn'] = self.label_encoders['Churn'].fit_transform(processed_df['Churn'])
        else:
            processed_df['Churn'] = self.label_encoders['Churn'].transform(processed_df['Churn'])
        
        return processed_df
    
    def split_data(self, df, target_column='Churn'):
        """Split data into train, validation, and test sets."""
        X = df.drop(target_column, axis=1)
        y = df[target_column]
        
        # First split: train+val vs test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y
        )
        
        # Second split: train vs validation
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=config.VALIDATION_SIZE, 
            random_state=config.RANDOM_STATE, stratify=y_temp
        )
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def scale_features(self, X_train, X_val, X_test):
        """Scale numerical features."""
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        X_test_scaled = self.scaler.transform(X_test)
        
        return X_train_scaled, X_val_scaled, X_test_scaled