# Streamlit web dashboard for AI monitoring and drift detection
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import os

# Import custom modules
from data_loader import DataLoader
from model_trainer import ModelTrainer
from drift_detector import DriftDetector
from utils import (
    create_feature_distribution_plot, 
    create_drift_summary_plot,
    create_model_performance_plot,
    simulate_data_drift,
    calculate_basic_statistics,
    format_drift_results,
    create_correlation_heatmap
)
import config

# Page configuration
st.set_page_config(
    page_title=config.PAGE_TITLE,
    page_icon=config.PAGE_ICON,
    layout="wide"
)

class AIMonitoringDashboard:
    """Main dashboard class for AI monitoring and drift detection."""
    
    def __init__(self):
        self.data_loader = DataLoader()
        self.model_trainer = ModelTrainer()
        
    def load_and_cache_data(self):
        """Load and cache the dataset."""
        if 'original_data' not in st.session_state:
            with st.spinner("Loading data..."):
                raw_data = self.data_loader.load_data()
                processed_data = self.data_loader.preprocess_data(raw_data)
                
                st.session_state.original_data = raw_data
                st.session_state.processed_data = processed_data
                
                # Split data
                X_train, X_val, X_test, y_train, y_val, y_test = self.data_loader.split_data(processed_data)
                st.session_state.data_splits = {
                    'X_train': X_train, 'X_val': X_val, 'X_test': X_test,
                    'y_train': y_train, 'y_val': y_val, 'y_test': y_test
                }
        
        return st.session_state.original_data, st.session_state.processed_data
    
    def train_models_section(self):
        """Model training section of the dashboard."""
        st.header("🤖 Model Training")
        
        if st.button("Train Models"):
            with st.spinner("Training models..."):
                data_splits = st.session_state.data_splits
                
                # Scale features
                X_train_scaled, X_val_scaled, X_test_scaled = self.data_loader.scale_features(
                    data_splits['X_train'], data_splits['X_val'], data_splits['X_test']
                )
                
                # Train models
                self.model_trainer.train_models(X_train_scaled, data_splits['y_train'])
                
                # Evaluate models
                results = self.model_trainer.evaluate_models(X_val_scaled, data_splits['y_val'])
                st.session_state.model_results = results
                
                st.success("Models trained successfully!")
        
        # Display model results if available
        if 'model_results' in st.session_state:
            st.subheader("Model Performance")
            
            # Create performance comparison plot
            fig = create_model_performance_plot(st.session_state.model_results)
            st.plotly_chart(fig, use_container_width=True)
            
            # Display results table
            results_df = pd.DataFrame(st.session_state.model_results).T
            st.dataframe(results_df.round(4))
    
    def drift_detection_section(self):
        """Drift detection section of the dashboard."""
        st.header("📊 Drift Detection")
        
        # Simulate current data with drift
        col1, col2 = st.columns(2)
        
        with col1:
            drift_intensity = st.slider("Drift Intensity", 0.0, 1.0, 0.1, 0.05)
        
        with col2:
            if st.button("Simulate Data Drift"):
                with st.spinner("Simulating data drift..."):
                    reference_data = st.session_state.processed_data
                    current_data = simulate_data_drift(reference_data, drift_intensity)
                    
                    # Initialize drift detector
                    feature_columns = [col for col in reference_data.columns if col != 'Churn']
                    drift_detector = DriftDetector(feature_columns)
                    
                    # Detect drift
                    drift_results = drift_detector.create_drift_dashboard_data(
                        reference_data, current_data
                    )
                    
                    st.session_state.drift_results = drift_results
                    st.session_state.reference_data = reference_data
                    st.session_state.current_data = current_data
                    
                    st.success("Drift analysis completed!")
        
        # Display drift results if available
        if 'drift_results' in st.session_state:
            self.display_drift_results()
    
    def display_drift_results(self):
        """Display comprehensive drift detection results."""
        drift_results = st.session_state.drift_results
        
        # Overall drift summary
        st.subheader("Overall Data Drift Summary")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                "Dataset Drift Detected",
                "Yes" if drift_results['data_drift']['dataset_drift'] else "No"
            )
        
        with col2:
            st.metric(
                "Drift Share",
                f"{drift_results['data_drift']['drift_share']:.2%}"
            )
        
        with col3:
            st.metric(
                "Drifted Columns",
                drift_results['data_drift']['number_of_drifted_columns']
            )
        
        # Column-wise drift analysis
        st.subheader("Feature-wise Drift Analysis")
        
        if drift_results['column_drift']:
            # Create drift summary plot
            fig = create_drift_summary_plot(drift_results['column_drift'])
            st.plotly_chart(fig, use_container_width=True)
            
            # Display detailed results table
            drift_df = format_drift_results(drift_results['column_drift'])
            st.dataframe(drift_df, use_container_width=True)
        
        # Feature distribution comparisons
        st.subheader("Feature Distribution Comparisons")
        
        feature_to_plot = st.selectbox(
            "Select feature to compare:",
            options=list(drift_results['column_drift'].keys())
        )
        
        if feature_to_plot:
            fig = create_feature_distribution_plot(
                st.session_state.reference_data,
                st.session_state.current_data,
                feature_to_plot
            )
            st.plotly_chart(fig, use_container_width=True)
    
    def data_overview_section(self):
        """Data overview section of the dashboard."""
        st.header("📋 Data Overview")
        
        original_data, processed_data = self.load_and_cache_data()
        
        # Basic statistics
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Original Data")
            st.write(f"Shape: {original_data.shape}")
            st.write(f"Missing values: {original_data.isnull().sum().sum()}")
            
            # Display first few rows
            st.dataframe(original_data.head())
        
        with col2:
            st.subheader("Processed Data")
            st.write(f"Shape: {processed_data.shape}")
            st.write(f"Missing values: {processed_data.isnull().sum().sum()}")
            
            # Display first few rows
            st.dataframe(processed_data.head())
        
        # Correlation heatmap
        st.subheader("Feature Correlations")
        fig = create_correlation_heatmap(processed_data)
        st.plotly_chart(fig, use_container_width=True)
        
        # Target distribution
        st.subheader("Target Distribution")
        churn_counts = original_data['Churn'].value_counts()
        fig = px.pie(values=churn_counts.values, names=churn_counts.index, 
                    title="Customer Churn Distribution")
        st.plotly_chart(fig, use_container_width=True)
    
    def run(self):
        """Run the main dashboard."""
        st.title(config.PAGE_TITLE)
        st.markdown("Monitor your AI models for data drift and performance degradation")
        
        # Sidebar navigation
        st.sidebar.title("Navigation")
        page = st.sidebar.selectbox(
            "Choose a section:",
            ["Data Overview", "Model Training", "Drift Detection"]
        )
        
        # Load data first
        self.load_and_cache_data()
        
        # Route to appropriate section
        if page == "Data Overview":
            self.data_overview_section()
        elif page == "Model Training":
            self.train_models_section()
        elif page == "Drift Detection":
            self.drift_detection_section()

# Run the dashboard
if __name__ == "__main__":
    dashboard = AIMonitoringDashboard()
    dashboard.run()