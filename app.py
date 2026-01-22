# AI Monitoring Dashboard - Main Application File
"""
AI Monitoring & Data Drift Detection Dashboard

A comprehensive Streamlit web application for monitoring machine learning models
and detecting data drift in customer churn prediction systems.

This application provides:
- Real-time data drift detection with statistical analysis
- Multi-model performance comparison and evaluation  
- Interactive drift simulation with configurable intensity
- Professional UI with responsive design and performance optimization
- Comprehensive prediction analysis with risk classification

Technical Features:
- Streamlit caching for optimal performance
- Plotly interactive visualizations
- Statistical drift detection (KS tests, Chi-square)
- Model persistence and loading
- Responsive design with custom CSS

Author: AI Monitoring Team
Version: 1.0.0
Created: 2026-01-20
License: MIT

Usage:
    streamlit run app.py
    
    Then navigate to http://localhost:8501 in your web browser.

Requirements:
    See requirements.txt for full dependency list.
    Key dependencies: streamlit, pandas, scikit-learn, plotly
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
from datetime import datetime
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Import custom modules for data processing and ML operations
from data_preparation import load_and_prepare_churn_data, simulate_drift_in_current_data
from model_utils import ChurnModelTrainer
from drift_analysis import analyze_all_features

# Configure Streamlit page settings
st.set_page_config(
    page_title="AI Monitoring Dashboard",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional styling
st.markdown("""
<style>
    /* Main header styling */
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    /* Metric card base styling */
    .metric-card {
        background-color: #f8f9fa;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin: 0.5rem 0;
    }
    
    /* Success state styling */
    .success-card {
        border-left-color: #28a745;
        background-color: #f8fff9;
    }
    
    /* Warning state styling */
    .warning-card {
        border-left-color: #ffc107;
        background-color: #fffdf5;
    }
    
    /* Danger state styling */
    .danger-card {
        border-left-color: #dc3545;
        background-color: #fff5f5;
    }
</style>
""", unsafe_allow_html=True)


def main():
    """
    Main application entry point.
    
    Orchestrates the entire dashboard application including:
    - Data loading and caching for optimal performance
    - Model initialization and validation
    - Navigation routing between different pages
    - Error handling and graceful degradation
    - Footer rendering with application metadata
    
    Uses Streamlit's caching decorators (@st.cache_data, @st.cache_resource)
    to optimize performance and ensure data/models are loaded only once per session.
    """
    
    @st.cache_data
    def load_data():
        """
        Load and cache the customer churn datasets.
        
        This function loads the original customer churn dataset and splits it into
        reference (training) and current (monitoring) datasets. The data is cached
        to avoid reloading on every interaction.
        
        Returns:
            tuple: A 3-tuple containing:
                - reference_data (pd.DataFrame): Training dataset (70% of data)
                - current_data (pd.DataFrame): Current dataset for monitoring (30% of data)
                - encoders (dict): Label encoders for categorical variables
                
        Raises:
            Exception: If data loading fails, returns (None, None, None)
        """
        try:
            return load_and_prepare_churn_data()
        except Exception as e:
            st.error(f"Failed to load data: {str(e)}")
            return None, None, None
    
    @st.cache_resource
    def load_models():
        """
        Load and cache the trained machine learning models.
        
        Attempts to load pre-trained models from the models/ directory.
        If models don't exist, the dashboard will still function but with
        limited model-dependent features.
        
        Returns:
            ChurnModelTrainer or None: 
                - ChurnModelTrainer instance if models loaded successfully
                - None if models cannot be loaded (enables graceful degradation)
        """
        try:
            trainer = ChurnModelTrainer()
            trainer.load_models()
            return trainer
        except Exception as e:
            st.warning(f"Models not available: {str(e)}. Some features will be limited.")
            return None

    # Application header
    st.markdown('<div class="main-header">🔍 AI Monitoring & Data Drift Detection Dashboard</div>', 
                unsafe_allow_html=True)
    
    # Load data and models with error handling
    with st.spinner("Loading data and models..."):
        reference_data, current_data, encoders = load_data()
        model_trainer = load_models()
    
    # Validate data loading
    if reference_data is None or current_data is None:
        st.error("❌ Failed to load data. Please check your data files and try again.")
        st.info("💡 Ensure 'data/customer_churn.csv' exists and is accessible.")
        return
    
    # Create sidebar navigation
    create_sidebar_navigation(reference_data, current_data)
    
    # Get selected page from sidebar
    page = st.session_state.get('selected_page', '🏠 Overview')
    
    # Route to appropriate page based on selection
    if page == "🏠 Overview":
        show_overview_page(reference_data, current_data)
    elif page == "📊 Data Analysis":
        show_data_analysis_page(reference_data, current_data)
    elif page == "🔍 Drift Detection":
        show_drift_detection_page(reference_data, current_data)
    elif page == "🤖 Model Performance":
        show_model_performance_page(model_trainer, current_data)
    elif page == "🔮 Predictions":
        show_predictions_page(model_trainer, current_data)
    
    # Application footer
    render_footer()


def create_sidebar_navigation(reference_data, current_data):
    """
    Create the sidebar navigation and quick statistics.
    
    Args:
        reference_data (pd.DataFrame): Reference dataset for statistics
        current_data (pd.DataFrame): Current dataset for statistics
    """
    st.sidebar.markdown("## 🔍 Navigation")
    
    # Page selection
    page = st.sidebar.selectbox(
        "Choose a page:",
        ["🏠 Overview", "📊 Data Analysis", "🔍 Drift Detection", "🤖 Model Performance", "🔮 Predictions"]
    )
    st.session_state.selected_page = page
    
    # Quick statistics
    st.sidebar.markdown("---")
    st.sidebar.markdown("## 📊 Quick Stats")
    
    total_records = len(reference_data) + len(current_data)
    features_count = len(reference_data.columns) - 1  # Exclude target column
    churn_rate = reference_data['Churn'].mean()
    
    st.sidebar.metric("Total Records", f"{total_records:,}")
    st.sidebar.metric("Features", features_count)
    st.sidebar.metric("Churn Rate", f"{churn_rate:.1%}")


def show_overview_page(reference_data, current_data):
    """
    Display the main overview page with key metrics and visualizations.
    
    Args:
        reference_data (pd.DataFrame): Reference dataset
        current_data (pd.DataFrame): Current dataset
    """
    # Key performance indicators
    col1, col2, col3, col4 = st.columns(4)
    
    total_records = len(reference_data) + len(current_data)
    features_count = len(reference_data.columns) - 1
    churn_rate = reference_data['Churn'].mean()
    model_count = len([f for f in os.listdir('models') if f.endswith('.joblib')]) if os.path.exists('models') else 0
    
    with col1:
        st.markdown('<div class="metric-card success-card">', unsafe_allow_html=True)
        st.metric("📊 Total Records", f"{total_records:,}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("🎯 Features", features_count)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        card_class = "warning-card" if churn_rate > 0.3 else "success-card"
        st.markdown(f'<div class="metric-card {card_class}">', unsafe_allow_html=True)
        st.metric("📈 Churn Rate", f"{churn_rate:.1%}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col4:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("🤖 Models", model_count)
        st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Visualization section
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Customer Retention Overview")
        churn_counts = reference_data['Churn'].value_counts()
        fig = px.pie(
            values=churn_counts.values,
            names=['Retained', 'Churned'],
            title="Customer Churn Distribution",
            color_discrete_sequence=['#28a745', '#dc3545']
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("📈 Feature Type Distribution")
        numerical_features = reference_data.select_dtypes(include=[np.number]).columns
        categorical_features = reference_data.select_dtypes(exclude=[np.number]).columns
        
        feature_types = pd.DataFrame({
            'Type': ['Numerical', 'Categorical'],
            'Count': [len(numerical_features), len(categorical_features)]
        })
        
        fig = px.bar(
            feature_types,
            x='Type',
            y='Count',
            title="Feature Distribution by Type",
            color='Type',
            color_discrete_sequence=['#1f77b4', '#ff7f0e']
        )
        st.plotly_chart(fig, use_container_width=True)


def show_data_analysis_page(reference_data, current_data):
    """
    Display comprehensive data analysis with comparisons and statistics.
    
    Args:
        reference_data (pd.DataFrame): Reference dataset for comparison
        current_data (pd.DataFrame): Current dataset for comparison
    """
    st.header("📊 Data Analysis & Comparison")
    
    # Dataset overview comparison
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📈 Reference Dataset")
        st.write(f"**Shape:** {reference_data.shape}")
        st.write(f"**Missing Values:** {reference_data.isnull().sum().sum()}")
        st.dataframe(reference_data.head(), use_container_width=True)
    
    with col2:
        st.subheader("📉 Current Dataset")
        st.write(f"**Shape:** {current_data.shape}")
        st.write(f"**Missing Values:** {current_data.isnull().sum().sum()}")
        st.dataframe(current_data.head(), use_container_width=True)
    
    # Interactive feature analysis
    st.subheader("🔍 Interactive Feature Analysis")
    
    numerical_features = [col for col in reference_data.select_dtypes(include=[np.number]).columns if col != 'Churn']
    selected_feature = st.selectbox("Select feature for detailed analysis:", numerical_features)
    
    if selected_feature:
        col1, col2 = st.columns(2)
        
        with col1:
            # Distribution comparison visualization
            fig = go.Figure()
            
            fig.add_trace(go.Histogram(
                x=reference_data[selected_feature],
                name='Reference',
                opacity=0.7,
                nbinsx=30,
                marker_color='blue'
            ))
            
            fig.add_trace(go.Histogram(
                x=current_data[selected_feature],
                name='Current',
                opacity=0.7,
                nbinsx=30,
                marker_color='red'
            ))
            
            fig.update_layout(
                title=f'Distribution Comparison: {selected_feature}',
                xaxis_title=selected_feature,
                yaxis_title='Frequency',
                barmode='overlay'
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Statistical comparison table
            ref_stats = reference_data[selected_feature].describe()
            curr_stats = current_data[selected_feature].describe()
            
            stats_df = pd.DataFrame({
                'Reference': ref_stats,
                'Current': curr_stats,
                'Difference': curr_stats - ref_stats
            })
            
            st.write(f"**Statistical Summary: {selected_feature}**")
            st.dataframe(stats_df, use_container_width=True)


def show_drift_detection_page(reference_data, current_data):
    """
    Display drift detection interface with simulation and analysis capabilities.
    
    Args:
        reference_data (pd.DataFrame): Reference dataset for drift comparison
        current_data (pd.DataFrame): Current dataset for drift analysis
    """
    st.header("🔍 Data Drift Detection & Analysis")
    
    # Drift simulation controls
    st.subheader("🎛️ Drift Simulation Controls")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        drift_intensity = st.slider(
            "Drift Intensity", 
            min_value=0.0, 
            max_value=0.5, 
            value=0.1, 
            step=0.05,
            help="Controls the amount of artificial drift to simulate (0 = no drift, 0.5 = high drift)"
        )
    
    with col2:
        if st.button("🔄 Simulate Drift", use_container_width=True):
            with st.spinner("Simulating data drift..."):
                st.session_state.drifted_data = simulate_drift_in_current_data(
                    current_data, drift_intensity=drift_intensity
                )
                st.session_state.drift_intensity = drift_intensity
            st.success(f"✅ Drift simulated with intensity: {drift_intensity:.1%}")
    
    with col3:
        if st.button("🔄 Reset to Original", use_container_width=True):
            if 'drifted_data' in st.session_state:
                del st.session_state.drifted_data
            if 'drift_intensity' in st.session_state:
                del st.session_state.drift_intensity
            st.success("✅ Data reset to original state")
    
    # Determine which dataset to analyze
    current_data_analysis = st.session_state.get('drifted_data', current_data)
    current_intensity = st.session_state.get('drift_intensity', 0.0)
    
    # Status indicator
    if current_intensity > 0:
        st.warning(f"📊 Analyzing **Drifted Data** (Intensity: {current_intensity:.1%})")
    else:
        st.info("📊 Analyzing **Original Data** (No artificial drift)")
    
    # Drift analysis execution
    if st.button("🔍 Analyze Data Drift", use_container_width=True):
        with st.spinner("Performing statistical drift analysis..."):
            drift_results = analyze_all_features(reference_data, current_data_analysis)
        
        # Display drift summary metrics
        display_drift_summary(drift_results)
        
        # Display detailed drift results
        display_drift_details(drift_results)
        
        # Create drift visualization
        create_drift_visualization(drift_results)


def display_drift_summary(drift_results):
    """
    Display high-level drift detection summary metrics.
    
    Args:
        drift_results (pd.DataFrame): Results from drift analysis
    """
    st.subheader("📊 Drift Detection Summary")
    
    total_features = len(drift_results)
    drifted_features = drift_results['drift_detected'].sum()
    drift_percentage = (drifted_features / total_features) * 100
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Features", total_features)
    
    with col2:
        st.metric("Drifted Features", drifted_features)
    
    with col3:
        st.metric("Drift Percentage", f"{drift_percentage:.1f}%")
    
    with col4:
        if drift_percentage > 50:
            severity = "🔴 HIGH RISK"
        elif drift_percentage > 20:
            severity = "🟡 MEDIUM RISK"
        else:
            severity = "🟢 LOW RISK"
        st.metric("Risk Level", severity)


def display_drift_details(drift_results):
    """
    Display detailed drift analysis results in tabular format.
    
    Args:
        drift_results (pd.DataFrame): Results from drift analysis
    """
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🚨 Features with Detected Drift")
        drifted_df = drift_results[drift_results['drift_detected']].copy()
        
        if not drifted_df.empty:
            drifted_df = drifted_df.sort_values('p_value')[['feature', 'p_value', 'mean_change_pct', 'drift_severity']]
            st.dataframe(drifted_df, use_container_width=True)
        else:
            st.success("🎉 No drift detected in any features!")
    
    with col2:
        st.subheader("✅ Stable Features")
        stable_df = drift_results[~drift_results['drift_detected']].copy()
        
        if not stable_df.empty:
            stable_df = stable_df.sort_values('p_value', ascending=False)[['feature', 'p_value']].head(10)
            st.dataframe(stable_df, use_container_width=True)
        else:
            st.warning("⚠️ All features show signs of drift!")


def create_drift_visualization(drift_results):
    """
    Create interactive visualization of drift detection results.
    
    Args:
        drift_results (pd.DataFrame): Results from drift analysis
    """
    if not drift_results.empty:
        st.subheader("📈 Drift Detection Visualization")
        
        # Create bar chart showing drift significance
        fig = go.Figure()
        
        colors = ['red' if detected else 'green' for detected in drift_results['drift_detected']]
        
        fig.add_trace(go.Bar(
            x=drift_results['feature'],
            y=-np.log10(drift_results['p_value']),  # Negative log for better visualization
            marker_color=colors,
            text=[f"{'Drift' if d else 'Stable'}" for d in drift_results['drift_detected']],
            textposition='auto',
            hovertemplate='<b>%{x}</b><br>-log10(p-value): %{y:.2f}<br>Status: %{text}<extra></extra>'
        ))
        
        # Add significance threshold line
        fig.add_hline(
            y=-np.log10(0.05), 
            line_dash="dash", 
            line_color="red", 
            annotation_text="Significance Threshold (p=0.05)"
        )
        
        fig.update_layout(
            title='Feature Drift Detection Results (Higher bars = More significant drift)',
            xaxis_title='Features',
            yaxis_title='-log10(p-value)',
            xaxis_tickangle=-45,
            height=500,
            showlegend=False
        )
        
        st.plotly_chart(fig, use_container_width=True)


def show_model_performance_page(model_trainer, current_data):
    """
    Display model performance metrics and comparisons.
    
    Args:
        model_trainer (ChurnModelTrainer or None): Trained model instance
        current_data (pd.DataFrame): Dataset for model evaluation
    """
    st.header("🤖 Model Performance Monitoring")
    
    if model_trainer is None:
        st.error("❌ Models not available. Please train models first using 'python train_model.py'")
        st.info("💡 The dashboard can still function for data analysis and drift detection.")
        return
    
    # Model evaluation section
    st.subheader("📊 Current Model Performance")
    
    try:
        # Prepare test data
        X_test = current_data.drop('Churn', axis=1)
        y_test = current_data['Churn']
        
        # Evaluate all available models
        results = model_trainer.evaluate(X_test, y_test)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Performance Metrics Comparison:**")
            results_df = pd.DataFrame(results).T
            st.dataframe(results_df.round(4), use_container_width=True)
        
        with col2:
            # Create radar chart for model comparison
            metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
            
            fig = go.Figure()
            
            for model_name in results.keys():
                values = [results[model_name][metric] for metric in metrics]
                fig.add_trace(go.Scatterpolar(
                    r=values,
                    theta=metrics,
                    fill='toself',
                    name=model_name.replace('_', ' ').title()
                ))
            
            fig.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                showlegend=True,
                title="Model Performance Radar Chart"
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        # Identify and highlight best performing model
        best_model = max(results.keys(), key=lambda x: results[x]['f1_score'])
        best_f1 = results[best_model]['f1_score']
        
        st.success(f"🏆 **Best Performing Model:** {best_model.replace('_', ' ').title()} (F1-Score: {best_f1:.4f})")
        
    except Exception as e:
        st.error(f"❌ Error evaluating models: {str(e)}")


def show_predictions_page(model_trainer, current_data):
    """
    Display model prediction interface with risk analysis.
    
    Args:
        model_trainer (ChurnModelTrainer or None): Trained model instance
        current_data (pd.DataFrame): Dataset for making predictions
    """
    st.header("🔮 Model Predictions & Risk Analysis")
    
    if model_trainer is None:
        st.error("❌ Models not available for predictions.")
        return
    
    # Prediction configuration controls
    col1, col2 = st.columns(2)
    
    with col1:
        sample_size = st.slider(
            "Sample Size", 
            min_value=5, 
            max_value=50, 
            value=10,
            help="Number of customers to analyze for churn prediction"
        )
    
    with col2:
        model_choice = st.selectbox(
            "Select Model", 
            ["logistic_regression", "random_forest"],
            help="Choose which trained model to use for predictions"
        )
    
    # Generate predictions
    if st.button("🔮 Generate Predictions", use_container_width=True):
        try:
            # Prepare sample data
            sample_data = current_data.head(sample_size)
            X_sample = sample_data.drop('Churn', axis=1)
            y_actual = sample_data['Churn']
            
            # Make predictions
            predictions, probabilities = model_trainer.predict(X_sample, model_choice)
            
            # Create results table
            results_df = create_prediction_results_table(predictions, probabilities, y_actual)
            st.dataframe(results_df, use_container_width=True)
            
            # Display summary metrics
            display_prediction_summary(predictions, probabilities, y_actual)
            
            # Create probability distribution visualization
            create_probability_distribution_chart(probabilities)
            
        except Exception as e:
            st.error(f"❌ Error generating predictions: {str(e)}")


def create_prediction_results_table(predictions, probabilities, y_actual):
    """
    Create a formatted table of prediction results.
    
    Args:
        predictions (np.array): Binary predictions (0/1)
        probabilities (np.array): Prediction probabilities
        y_actual (pd.Series): Actual churn values
        
    Returns:
        pd.DataFrame: Formatted results table
    """
    return pd.DataFrame({
        'Customer_ID': range(1, len(predictions) + 1),
        'Actual': ['Churn' if x == 1 else 'Stay' for x in y_actual],
        'Predicted': ['Churn' if x == 1 else 'Stay' for x in predictions],
        'Churn_Probability': [f"{prob[1]:.3f}" for prob in probabilities],
        'Risk_Level': [
            '🔴 HIGH' if prob[1] > 0.7 else 
            '🟡 MEDIUM' if prob[1] > 0.3 else 
            '🟢 LOW' 
            for prob in probabilities
        ],
        'Prediction_Accuracy': [
            '✅ Correct' if pred == actual else '❌ Incorrect' 
            for pred, actual in zip(predictions, y_actual)
        ]
    })


def display_prediction_summary(predictions, probabilities, y_actual):
    """
    Display summary metrics for the prediction results.
    
    Args:
        predictions (np.array): Binary predictions
        probabilities (np.array): Prediction probabilities  
        y_actual (pd.Series): Actual values
    """
    accuracy = (predictions == y_actual.values).mean()
    high_risk_count = sum(1 for prob in probabilities if prob[1] > 0.7)
    avg_churn_prob = np.mean([prob[1] for prob in probabilities])
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Prediction Accuracy", f"{accuracy:.1%}")
    
    with col2:
        st.metric("High Risk Customers", high_risk_count)
    
    with col3:
        st.metric("Average Churn Probability", f"{avg_churn_prob:.3f}")


def create_probability_distribution_chart(probabilities):
    """
    Create a histogram showing the distribution of churn probabilities.
    
    Args:
        probabilities (np.array): Prediction probabilities
    """
    st.subheader("📈 Churn Probability Distribution")
    
    prob_values = [prob[1] for prob in probabilities]
    
    fig = px.histogram(
        x=prob_values,
        nbins=20,
        title="Distribution of Churn Probabilities",
        labels={'x': 'Churn Probability', 'y': 'Number of Customers'},
        color_discrete_sequence=['#1f77b4']
    )
    
    # Add risk threshold lines
    fig.add_vline(
        x=0.3, 
        line_dash="dash", 
        line_color="orange", 
        annotation_text="Medium Risk Threshold (30%)"
    )
    fig.add_vline(
        x=0.7, 
        line_dash="dash", 
        line_color="red", 
        annotation_text="High Risk Threshold (70%)"
    )
    
    st.plotly_chart(fig, use_container_width=True)


def render_footer():
    """Render the application footer with metadata and timestamp."""
    st.markdown("---")
    st.markdown(
        f"<div style='text-align: center; color: #666; padding: 1rem;'>"
        f"🔍 AI Monitoring Dashboard | "
        f"Built with Streamlit | "
        f"Last Updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        f"</div>", 
        unsafe_allow_html=True
    )


# Application entry point
if __name__ == "__main__":
    main()