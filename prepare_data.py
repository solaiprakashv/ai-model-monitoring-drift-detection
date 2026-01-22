# Simple data preparation script for customer churn dataset
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import os

def load_customer_churn_data():
    """
    Load the customer churn dataset from the data folder.
    
    Returns:
        pd.DataFrame: Raw customer churn data
    """
    print("Loading customer churn dataset...")
    
    # Load the dataset
    data_path = os.path.join("data", "customer_churn.csv")
    df = pd.read_csv(data_path)
    
    print(f"Dataset loaded successfully!")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    return df

def handle_missing_values(df):
    """
    Handle missing values in the dataset.
    
    Args:
        df (pd.DataFrame): Input dataframe
        
    Returns:
        pd.DataFrame: Dataframe with missing values handled
    """
    print("\nHandling missing values...")
    
    # Create a copy to avoid modifying original data
    df_clean = df.copy()
    
    # Check for missing values
    missing_before = df_clean.isnull().sum().sum()
    print(f"Missing values before cleaning: {missing_before}")
    
    # Handle TotalCharges column (convert to numeric and fill missing values)
    if 'TotalCharges' in df_clean.columns:
        # Convert TotalCharges to numeric, coerce errors to NaN
        df_clean['TotalCharges'] = pd.to_numeric(df_clean['TotalCharges'], errors='coerce')
        
        # Fill missing TotalCharges with 0 (for new customers)
        df_clean['TotalCharges'].fillna(0, inplace=True)
        print("TotalCharges converted to numeric and missing values filled with 0")
    
    # Check for any other missing values and handle them
    for column in df_clean.columns:
        if df_clean[column].isnull().sum() > 0:
            if df_clean[column].dtype == 'object':
                # For categorical columns, fill with mode
                mode_value = df_clean[column].mode()[0]
                df_clean[column].fillna(mode_value, inplace=True)
                print(f"Filled missing values in {column} with mode: {mode_value}")
            else:
                # For numerical columns, fill with median
                median_value = df_clean[column].median()
                df_clean[column].fillna(median_value, inplace=True)
                print(f"Filled missing values in {column} with median: {median_value}")
    
    missing_after = df_clean.isnull().sum().sum()
    print(f"Missing values after cleaning: {missing_after}")
    
    return df_clean

def encode_categorical_features(df):
    """
    Encode categorical features using LabelEncoder.
    
    Args:
        df (pd.DataFrame): Input dataframe
        
    Returns:
        tuple: (encoded_dataframe, label_encoders_dict)
    """
    print("\nEncoding categorical features...")
    
    # Create a copy to avoid modifying original data
    df_encoded = df.copy()
    label_encoders = {}
    
    # Remove customerID as it's not useful for modeling
    if 'customerID' in df_encoded.columns:
        df_encoded = df_encoded.drop('customerID', axis=1)
        print("Removed customerID column")
    
    # Identify categorical columns
    categorical_columns = df_encoded.select_dtypes(include=['object']).columns.tolist()
    print(f"Categorical columns to encode: {categorical_columns}")
    
    # Encode each categorical column
    for column in categorical_columns:
        le = LabelEncoder()
        df_encoded[column] = le.fit_transform(df_encoded[column])
        label_encoders[column] = le
        
        # Show encoding mapping
        unique_values = df[column].unique()
        encoded_values = le.transform(unique_values)
        mapping = dict(zip(unique_values, encoded_values))
        print(f"{column} encoding: {mapping}")
    
    print(f"Encoded {len(categorical_columns)} categorical columns")
    
    return df_encoded, label_encoders

def split_into_reference_and_current(df, test_size=0.3, random_state=42):
    """
    Split the dataset into reference (training) and current (new incoming) datasets.
    
    Args:
        df (pd.DataFrame): Input dataframe
        test_size (float): Proportion of data to use as current dataset
        random_state (int): Random state for reproducibility
        
    Returns:
        tuple: (reference_data, current_data)
    """
    print(f"\nSplitting dataset into reference and current datasets...")
    
    # Separate features and target
    if 'Churn' in df.columns:
        X = df.drop('Churn', axis=1)
        y = df['Churn']
        
        # Split the data while maintaining class distribution
        X_ref, X_curr, y_ref, y_curr = train_test_split(
            X, y, 
            test_size=test_size, 
            random_state=random_state, 
            stratify=y
        )
        
        # Combine features and target back together
        reference_data = pd.concat([X_ref, y_ref], axis=1)
        current_data = pd.concat([X_curr, y_curr], axis=1)
        
    else:
        # If no target column, split without stratification
        reference_data, current_data = train_test_split(
            df, 
            test_size=test_size, 
            random_state=random_state
        )
    
    print(f"Reference dataset shape: {reference_data.shape}")
    print(f"Current dataset shape: {current_data.shape}")
    
    # Show class distribution if target exists
    if 'Churn' in df.columns:
        print(f"Reference dataset churn distribution:")
        print(reference_data['Churn'].value_counts(normalize=True))
        print(f"Current dataset churn distribution:")
        print(current_data['Churn'].value_counts(normalize=True))
    
    return reference_data, current_data

def main():
    """
    Main function to execute the data preparation pipeline.
    """
    print("=" * 60)
    print("CUSTOMER CHURN DATA PREPARATION PIPELINE")
    print("=" * 60)
    
    # Step 1: Load the data
    raw_data = load_customer_churn_data()
    
    # Step 2: Handle missing values
    clean_data = handle_missing_values(raw_data)
    
    # Step 3: Encode categorical features
    encoded_data, encoders = encode_categorical_features(clean_data)
    
    # Step 4: Split into reference and current datasets
    reference_data, current_data = split_into_reference_and_current(encoded_data)
    
    # Display summary statistics
    print("\n" + "=" * 60)
    print("DATA PREPARATION SUMMARY")
    print("=" * 60)
    print(f"Original dataset shape: {raw_data.shape}")
    print(f"Final encoded dataset shape: {encoded_data.shape}")
    print(f"Reference dataset shape: {reference_data.shape}")
    print(f"Current dataset shape: {current_data.shape}")
    print(f"Number of features: {len(encoded_data.columns) - 1}")  # -1 for target column
    print(f"Categorical encoders created: {len(encoders)}")
    
    # Show first few rows of each dataset
    print("\nReference dataset (first 5 rows):")
    print(reference_data.head())
    
    print("\nCurrent dataset (first 5 rows):")
    print(current_data.head())
    
    # Save the prepared datasets (optional)
    save_data = input("\nDo you want to save the prepared datasets? (y/n): ").lower().strip()
    if save_data == 'y':
        # Create output directory
        output_dir = "prepared_data"
        os.makedirs(output_dir, exist_ok=True)
        
        # Save datasets
        reference_data.to_csv(os.path.join(output_dir, "reference_data.csv"), index=False)
        current_data.to_csv(os.path.join(output_dir, "current_data.csv"), index=False)
        encoded_data.to_csv(os.path.join(output_dir, "full_encoded_data.csv"), index=False)
        
        print(f"Datasets saved to {output_dir}/ folder")
    
    print("\n✅ Data preparation completed successfully!")
    
    return reference_data, current_data, encoders

if __name__ == "__main__":
    reference_data, current_data, encoders = main()