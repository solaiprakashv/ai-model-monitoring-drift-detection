# Simple data preparation functions for customer churn analysis
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import os

def load_and_prepare_churn_data(data_path="data/customer_churn.csv", test_size=0.3, random_state=42):
    """
    Complete pipeline to load and prepare customer churn data.
    
    Args:
        data_path (str): Path to the CSV file
        test_size (float): Proportion for current dataset split
        random_state (int): Random state for reproducibility
        
    Returns:
        tuple: (reference_data, current_data, label_encoders)
    """
    
    # Load data
    print("Loading customer churn data...")
    df = pd.read_csv(data_path)
    print(f"Loaded {df.shape[0]} rows and {df.shape[1]} columns")
    
    # Handle missing values
    print("Handling missing values...")
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'].fillna(0, inplace=True)
    
    # Remove customerID
    if 'customerID' in df.columns:
        df = df.drop('customerID', axis=1)
    
    # Encode categorical features
    print("Encoding categorical features...")
    label_encoders = {}
    categorical_columns = df.select_dtypes(include=['object']).columns
    
    for column in categorical_columns:
        le = LabelEncoder()
        df[column] = le.fit_transform(df[column])
        label_encoders[column] = le
    
    # Split into reference and current datasets
    print("Splitting into reference and current datasets...")
    if 'Churn' in df.columns:
        X = df.drop('Churn', axis=1)
        y = df['Churn']
        
        X_ref, X_curr, y_ref, y_curr = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        reference_data = pd.concat([X_ref, y_ref], axis=1)
        current_data = pd.concat([X_curr, y_curr], axis=1)
    else:
        reference_data, current_data = train_test_split(
            df, test_size=test_size, random_state=random_state
        )
    
    print(f"Reference data: {reference_data.shape}")
    print(f"Current data: {current_data.shape}")
    
    return reference_data, current_data, label_encoders

def simulate_drift_in_current_data(current_data, drift_intensity=0.1, drift_columns=None):
    """
    Simulate data drift by adding noise to specified columns.
    
    Args:
        current_data (pd.DataFrame): Current dataset
        drift_intensity (float): Intensity of drift (0.0 to 1.0)
        drift_columns (list): Columns to add drift to (None = all numerical)
        
    Returns:
        pd.DataFrame: Current data with simulated drift
    """
    drifted_data = current_data.copy()
    
    if drift_columns is None:
        # Apply drift to all numerical columns except target
        drift_columns = drifted_data.select_dtypes(include=[np.number]).columns
        drift_columns = [col for col in drift_columns if col != 'Churn']
    
    print(f"Applying drift to columns: {drift_columns}")
    
    for column in drift_columns:
        if column in drifted_data.columns:
            # Add gaussian noise proportional to column's standard deviation
            noise = np.random.normal(0, drift_intensity * drifted_data[column].std(), 
                                   size=len(drifted_data))
            drifted_data[column] = drifted_data[column] + noise
    
    return drifted_data

# Example usage
if __name__ == "__main__":
    # Load and prepare data
    reference_data, current_data, encoders = load_and_prepare_churn_data()
    
    # Show basic info
    print("\n" + "="*50)
    print("DATA SUMMARY")
    print("="*50)
    print(f"Reference dataset shape: {reference_data.shape}")
    print(f"Current dataset shape: {current_data.shape}")
    print(f"Features: {list(reference_data.columns[:-1])}")  # Exclude target
    print(f"Target column: Churn")
    
    # Show churn distribution
    print(f"\nChurn distribution in reference data:")
    print(reference_data['Churn'].value_counts(normalize=True))
    
    # Simulate drift
    print(f"\nSimulating data drift...")
    drifted_current_data = simulate_drift_in_current_data(current_data, drift_intensity=0.2)
    
    # Compare some statistics
    print(f"\nComparison of MonthlyCharges (before/after drift):")
    print(f"Original mean: {current_data['MonthlyCharges'].mean():.2f}")
    print(f"Drifted mean: {drifted_current_data['MonthlyCharges'].mean():.2f}")
    print(f"Original std: {current_data['MonthlyCharges'].std():.2f}")
    print(f"Drifted std: {drifted_current_data['MonthlyCharges'].std():.2f}")
    
    print("\n✅ Data preparation and drift simulation completed!")