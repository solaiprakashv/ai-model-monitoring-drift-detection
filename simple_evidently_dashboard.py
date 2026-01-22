# Enhanced Streamlit Dashboard for AI Monitoring & Data Drift Detection
"""
AI Monitoring Dashboard - Professional Streamlit Application

This dashboard provides comprehensive monitoring capabilities for machine learning models,
including data drift detection, model performance tracking, and real-time predictions.

Key Features:
- Real-time data drift detection with statistical analysis
- Multi-model performance comparison and evaluation
- Interactive drift simulation with configurable intensity
- Professional UI with responsive design and caching optimization
- Comprehensive prediction analysis with risk classification

Author: AI Monitoring Team
Version: 1.0.0
Last Updated: 2026-01-20

Usage:
    streamlit run simple_evidently_dashboard.py

Requirements:
    - Python 3.8+
    - Streamlit 1.28+
    - See requirements.txt for full dependencies
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Import our custom modules for data processing and analysis
from data_preparation import load_and_prepare_churn_data, simulate_drift_in_current_data
from model_utils import ChurnModelTrainer
from drift_analysis import analyze_all_features

# Page configuration
st.set_page_config(
    page_title="AI Monitoring Dashboard",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin: 0.5rem 0;
    }
    .success-card {
        border-left-color: #28a745;
        background-color: #f8fff9;
    }
    .warning-card {
        border-left-color: #ffc107;
        background-color: #fffdf5;
    }
    .danger-card {
        border-left-color: #dc3545;
        background-color: #fff5f5;
    }
</style>
""", unsafe_allow_html=True)

def main():
    """Main dashboard function."""
    
    # Header
    st.markdown('<div class="main-header">🔍 AI Monitoring & Drift Detection Dashboard</div>', unsafe_allow_html=True)
    
    # Load data
    @st.cache_data
    def load_data():
        return load_and_prepare_churn_data()
    
    @st.cache_resource
    def load_models():
        try:
            trainer = ChurnModelTrainer()
            trainer.load_models()
            return trainer
        except Exception as e:
            st.error(f"Error loading models: {str(e)}")
            return None
    
    # Load data and models
    with st.spinner("Loading data and models..."):
        reference_data, current_data, encoders = load_data()
        model_trainer = load_models()
    
    if reference_data is None:
        st.error("Failed to load data. Please check your data files.")
        return
    
    # Sidebar navigation
    st.sidebar.markdown("## 🔍 Navigation")
    page = st.sidebar.selectbox(
        "Choose a page:",
        ["🏠 Overview", "📊 Data Analysis", "🔍 Drift Detection", "🤖 Model Performance", "🔮 Predictions"]
    )
    
    # Quick stats in sidebar
    st.sidebar.markdown("---")
    st.sidebar.markdown("## 📊 Quick Stats")
    st.sidebar.metric("Total Records", f"{len(reference_data) + len(current_data):,}")
    st.sidebar.metric("Features", len(reference_data.columns) - 1)
    st.sidebar.metric("Churn Rate", f"{reference_data['Churn'].mean():.1%}")
    
    # Main content based on page selection
    if page == "🏠 Overview":
        show_overview(reference_data, current_data)
    elif page == "📊 Data Analysis":
        show_data_analysis(reference_data, current_data)
    elif page == "🔍 Drift Detection":
        show_drift_detection(reference_data, current_data)
    elif page == "🤖 Model Performance":
        show_model_performance(model_trainer, current_data)
    elif page == "🔮 Predictions":
        show_predictions(model_trainer, current_data)
    
    # Footer
    st.markdown("---")
    st.markdown(
        f"<div style='text-align: center; color: #666;'>"
        f"🔍 AI Monitoring Dashboard | Last Updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        f"</div>", 
        unsafe_allow_html=True
    )

def show_overview(reference_data, current_data):
    """Show overview page."""
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown('<div class="metric-card success-card">', unsafe_allow_html=True)
        st.metric("📊 Total Records", f"{len(reference_data) + len(current_data):,}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("🎯 Features", len(reference_data.columns) - 1)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        churn_rate = reference_data['Churn'].mean()
        card_class = "warning-card" if churn_rate > 0.3 else "success-card"
        st.markdown(f'<div class="metric-card {card_class}">', unsafe_allow_html=True)
        st.metric("📈 Churn Rate", f"{churn_rate:.1%}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col4:
        model_count = len([f for f in os.listdir('models') if f.endswith('.joblib')]) if os.path.exists('models') else 0
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("🤖 Models", model_count)
        st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Churn Distribution")
        churn_counts = reference_data['Churn'].value_counts()
        fig = px.pie(
            values=churn_counts.values,
            names=['Retained', 'Churned'],
            title="Customer Retention Overview",
            color_discrete_sequence=['#28a745', '#dc3545']
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("📈 Feature Types")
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
            title="Feature Distribution",
            color='Type',
            color_discrete_sequence=['#1f77b4', '#ff7f0e']
        )
        st.plotly_chart(fig, use_container_width=True)

def show_data_analysis(reference_data, current_data):
    """Show data analysis page."""
    st.header("📊 Data Analysis")
    
    # Dataset comparison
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
    
    # Feature analysis
    st.subheader("🔍 Feature Analysis")
    
    numerical_features = [col for col in reference_data.select_dtypes(include=[np.number]).columns if col != 'Churn']
    selected_feature = st.selectbox("Select feature to analyze:", numerical_features)
    
    if selected_feature:
        col1, col2 = st.columns(2)
        
        with col1:
            # Distribution comparison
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
                title=f'Distribution: {selected_feature}',
                xaxis_title=selected_feature,
                yaxis_title='Frequency',
                barmode='overlay'
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Statistical summary
            ref_stats = reference_data[selected_feature].describe()
            curr_stats = current_data[selected_feature].describe()
            
            stats_df = pd.DataFrame({
                'Reference': ref_stats,
                'Current': curr_stats,
                'Difference': curr_stats - ref_stats
            })
            
            st.write(f"**Statistical Summary: {selected_feature}**")
            st.dataframe(stats_df, use_container_width=True)

def show_drift_detection(reference_data, current_data):
    """Show drift detection page."""
    st.header("🔍 Data Drift Detection")
    
    # Drift simulation controls
    st.subheader("🎛️ Drift Simulation")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        drift_intensity = st.slider("Drift Intensity", 0.0, 0.5, 0.1, 0.05)
    
    with col2:
        if st.button("🔄 Simulate Drift", use_container_width=True):
            st.session_state.drifted_data = simulate_drift_in_current_data(
                current_data, drift_intensity=drift_intensity
            )
            st.session_state.drift_intensity = drift_intensity
            st.success(f"Drift simulated with intensity: {drift_intensity:.1%}")
    
    with col3:
        if st.button("🔄 Reset Data", use_container_width=True):
            if 'drifted_data' in st.session_state:
                del st.session_state.drifted_data
            if 'drift_intensity' in st.session_state:
                del st.session_state.drift_intensity
            st.success("Data reset to original")
    
    # Use drifted data if available
    current_data_analysis = st.session_state.get('drifted_data', current_data)
    current_intensity = st.session_state.get('drift_intensity', 0.0)
    
    # Status indicator
    if current_intensity > 0:
        st.warning(f"📊 Analyzing **Drifted Data** (Intensity: {current_intensity:.1%})")
    else:
        st.info("📊 Analyzing **Original Data**")
    
    # Perform drift analysis
    if st.button("🔍 Analyze Drift", use_container_width=True):
        with st.spinner("Analyzing drift..."):
            drift_results = analyze_all_features(reference_data, current_data_analysis)
        
        # Drift summary
        st.subheader("📊 Drift Detection Results")
        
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
            severity = "🔴 HIGH" if drift_percentage > 50 else "🟡 MEDIUM" if drift_percentage > 20 else "🟢 LOW"
            st.metric("Risk Level", severity)
        
        # Detailed results
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🚨 Features with Drift")
            drifted_df = drift_results[drift_results['drift_detected']].copy()
            
            if not drifted_df.empty:
                drifted_df = drifted_df.sort_values('p_value')[['feature', 'p_value', 'mean_change_pct', 'drift_severity']]
                st.dataframe(drifted_df, use_container_width=True)
            else:
                st.success("No drift detected!")
        
        with col2:
            st.subheader("✅ Stable Features")
            stable_df = drift_results[~drift_results['drift_detected']].copy()
            
            if not stable_df.empty:
                stable_df = stable_df.sort_values('p_value', ascending=False)[['feature', 'p_value']].head(10)
                st.dataframe(stable_df, use_container_width=True)
            else:
                st.warning("All features show drift!")
        
        # Visualization
        if not drift_results.empty:
            st.subheader("📈 Drift Visualization")
            
            fig = go.Figure()
            
            colors = ['red' if detected else 'green' for detected in drift_results['drift_detected']]
            
            fig.add_trace(go.Bar(
                x=drift_results['feature'],
                y=-np.log10(drift_results['p_value']),
                marker_color=colors,
                text=[f"{'Drift' if d else 'Stable'}" for d in drift_results['drift_detected']],
                textposition='auto'
            ))
            
            fig.add_hline(y=-np.log10(0.05), line_dash="dash", line_color="red", 
                         annotation_text="Significance Threshold")
            
            fig.update_layout(
                title='Feature Drift Detection (-log10 p-value)',
                xaxis_title='Features',
                yaxis_title='-log10(p-value)',
                xaxis_tickangle=-45,
                height=500
            )
            
            st.plotly_chart(fig, use_container_width=True)

def show_model_performance(model_trainer, current_data):
    """Show model performance page."""
    st.header("🤖 Model Performance")
    
    if model_trainer is None:
        st.error("Models not loaded. Please check if models exist in the 'models/' directory.")
        return
    
    # Model evaluation
    st.subheader("📊 Model Evaluation")
    
    try:
        X_test = current_data.drop('Churn', axis=1)
        y_test = current_data['Churn']
        
        results = model_trainer.evaluate(X_test, y_test)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Performance Metrics:**")
            results_df = pd.DataFrame(results).T
            st.dataframe(results_df.round(4), use_container_width=True)
        
        with col2:
            # Performance radar chart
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
                title="Model Performance Comparison"
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        # Best model
        best_model = max(results.keys(), key=lambda x: results[x]['f1_score'])
        best_f1 = results[best_model]['f1_score']
        
        st.success(f"🏆 **Best Model:** {best_model.replace('_', ' ').title()} (F1: {best_f1:.4f})")
        
    except Exception as e:
        st.error(f"Error evaluating models: {str(e)}")

def show_predictions(model_trainer, current_data):
    """Show predictions page."""
    st.header("🔮 Model Predictions")
    
    if model_trainer is None:
        st.error("Models not loaded.")
        return
    
    # Prediction controls
    col1, col2 = st.columns(2)
    
    with col1:
        sample_size = st.slider("Sample Size", 5, 50, 10)
    
    with col2:
        model_choice = st.selectbox("Select Model", ["logistic_regression", "random_forest"])
    
    # Generate predictions
    if st.button("🔮 Generate Predictions", use_container_width=True):
        try:
            sample_data = current_data.head(sample_size)
            X_sample = sample_data.drop('Churn', axis=1)
            y_actual = sample_data['Churn']
            
            predictions, probabilities = model_trainer.predict(X_sample, model_choice)
            
            # Results table
            results_df = pd.DataFrame({
                'Customer_ID': range(1, len(predictions) + 1),
                'Actual': ['Churn' if x == 1 else 'Stay' for x in y_actual],
                'Predicted': ['Churn' if x == 1 else 'Stay' for x in predictions],
                'Churn_Prob': [f"{prob[1]:.3f}" for prob in probabilities],
                'Risk_Level': ['🔴 HIGH' if prob[1] > 0.7 else '🟡 MEDIUM' if prob[1] > 0.3 else '🟢 LOW' 
                              for prob in probabilities],
                'Correct': ['✅' if pred == actual else '❌' 
                           for pred, actual in zip(predictions, y_actual)]
            })
            
            st.dataframe(results_df, use_container_width=True)
            
            # Summary metrics
            accuracy = (predictions == y_actual.values).mean()
            high_risk = sum(1 for prob in probabilities if prob[1] > 0.7)
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Accuracy", f"{accuracy:.1%}")
            
            with col2:
                st.metric("High Risk", high_risk)
            
            with col3:
                avg_prob = np.mean([prob[1] for prob in probabilities])
                st.metric("Avg Churn Prob", f"{avg_prob:.3f}")
            
            # Probability distribution
            st.subheader("📈 Churn Probability Distribution")
            
            prob_values = [prob[1] for prob in probabilities]
            
            fig = px.histogram(
                x=prob_values,
                nbins=20,
                title="Distribution of Churn Probabilities",
                labels={'x': 'Churn Probability', 'y': 'Count'}
            )
            
            fig.add_vline(x=0.3, line_dash="dash", line_color="orange", 
                         annotation_text="Medium Risk")
            fig.add_vline(x=0.7, line_dash="dash", line_color="red", 
                         annotation_text="High Risk")
            
            st.plotly_chart(fig, use_container_width=True)
            
        except Exception as e:
            st.error(f"Error generating predictions: {str(e)}")

if __name__ == "__main__":
    main()