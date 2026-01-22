# Professional Streamlit Dashboard for AI Monitoring & Drift Detection
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Import our custom modules
from data_preparation import load_and_prepare_churn_data, simulate_drift_in_current_data
from model_utils import ChurnModelTrainer
from drift_analysis import analyze_all_features

# Page configuration
st.set_page_config(
    page_title="AI Monitoring Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional styling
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
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .success-metric {
        border-left-color: #28a745;
    }
    .warning-metric {
        border-left-color: #ffc107;
    }
    .danger-metric {
        border-left-color: #dc3545;
    }
    .sidebar-info {
        background-color: #e8f4fd;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

class AIMonitoringDashboard:
    """Professional AI Monitoring Dashboard using Streamlit."""
    
    def __init__(self):
        self.model_trainer = None
        self.reference_data = None
        self.current_data = None
        self.encoders = None
        
    @st.cache_data
    def load_data(_self):
        """Load and cache the datasets."""
        try:
            reference_data, current_data, encoders = load_and_prepare_churn_data()
            return reference_data, current_data, encoders
        except Exception as e:
            st.error(f"Error loading data: {str(e)}")
            return None, None, None
    
    @st.cache_resource
    def load_models(_self):
        """Load and cache the trained models."""
        try:
            trainer = ChurnModelTrainer()
            trainer.load_models()
            return trainer
        except Exception as e:
            st.error(f"Error loading models: {str(e)}")
            return None
    
    def create_sidebar(self):
        """Create the sidebar with navigation and controls."""
        st.sidebar.markdown('<div class="main-header">🔍 AI Monitor</div>', unsafe_allow_html=True)
        
        # Navigation
        page = st.sidebar.selectbox(
            "📋 Navigation",
            ["🏠 Overview", "📊 Data Analysis", "🤖 Model Performance", "🔍 Drift Detection", "🔮 Predictions"]
        )
        
        st.sidebar.markdown('<div class="sidebar-info">', unsafe_allow_html=True)
        st.sidebar.markdown("**📈 Quick Stats**")
        
        if self.reference_data is not None:
            st.sidebar.metric("Total Customers", f"{len(self.reference_data) + len(self.current_data):,}")
            st.sidebar.metric("Features", len(self.reference_data.columns) - 1)
            churn_rate = self.reference_data['Churn'].mean()
            st.sidebar.metric("Churn Rate", f"{churn_rate:.1%}")
        
        st.sidebar.markdown('</div>', unsafe_allow_html=True)
        
        # Drift simulation controls
        st.sidebar.markdown("---")
        st.sidebar.markdown("**🎛️ Drift Simulation**")
        drift_intensity = st.sidebar.slider("Drift Intensity", 0.0, 0.5, 0.1, 0.05)
        
        if st.sidebar.button("🔄 Simulate Drift"):
            st.session_state.drift_intensity = drift_intensity
            st.session_state.simulate_drift = True
        
        return page, drift_intensity
    
    def show_overview_page(self):
        """Display the overview page."""
        st.markdown('<div class="main-header">📊 AI Monitoring & Drift Detection Dashboard</div>', unsafe_allow_html=True)
        
        # Key metrics row
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown('<div class="metric-card success-metric">', unsafe_allow_html=True)
            st.metric("📊 Dataset Size", f"{len(self.reference_data) + len(self.current_data):,}")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("🎯 Features", len(self.reference_data.columns) - 1)
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col3:
            churn_rate = self.reference_data['Churn'].mean()
            st.markdown('<div class="metric-card warning-metric">', unsafe_allow_html=True)
            st.metric("📈 Churn Rate", f"{churn_rate:.1%}")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col4:
            model_count = len([f for f in os.listdir('models') if f.endswith('.joblib')]) if os.path.exists('models') else 0
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("🤖 Models", model_count)
            st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Project status
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📋 Project Status")
            
            status_data = {
                "Component": ["Data Pipeline", "Model Training", "Drift Detection", "Dashboard"],
                "Status": ["✅ Active", "✅ Active", "✅ Active", "✅ Active"],
                "Last Updated": [datetime.now().strftime("%Y-%m-%d")] * 4
            }
            
            st.dataframe(pd.DataFrame(status_data), use_container_width=True)
        
        with col2:
            st.subheader("🎯 Quick Actions")
            
            if st.button("🔄 Refresh Data", use_container_width=True):
                st.cache_data.clear()
                st.rerun()
            
            if st.button("🤖 Retrain Models", use_container_width=True):
                st.info("Model retraining would be triggered here in production")
            
            if st.button("📊 Generate Report", use_container_width=True):
                st.info("Comprehensive report generation would start here")
        
        # Dataset overview
        st.subheader("📊 Dataset Overview")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Churn distribution
            churn_counts = self.reference_data['Churn'].value_counts()
            fig = px.pie(
                values=churn_counts.values, 
                names=['Stay', 'Churn'],
                title="Customer Churn Distribution",
                color_discrete_sequence=['#28a745', '#dc3545']
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Feature types
            numerical_features = self.reference_data.select_dtypes(include=[np.number]).columns
            categorical_features = self.reference_data.select_dtypes(exclude=[np.number]).columns
            
            feature_types = pd.DataFrame({
                'Type': ['Numerical', 'Categorical'],
                'Count': [len(numerical_features), len(categorical_features)]
            })
            
            fig = px.bar(
                feature_types, 
                x='Type', 
                y='Count',
                title="Feature Types Distribution",
                color='Type',
                color_discrete_sequence=['#1f77b4', '#ff7f0e']
            )
            st.plotly_chart(fig, use_container_width=True)
    
    def show_data_analysis_page(self):
        """Display the data analysis page."""
        st.header("📊 Data Analysis")
        
        # Dataset comparison
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📈 Reference Dataset")
            st.write(f"**Shape:** {self.reference_data.shape}")
            st.write(f"**Missing Values:** {self.reference_data.isnull().sum().sum()}")
            st.dataframe(self.reference_data.head(), use_container_width=True)
        
        with col2:
            st.subheader("📉 Current Dataset")
            st.write(f"**Shape:** {self.current_data.shape}")
            st.write(f"**Missing Values:** {self.current_data.isnull().sum().sum()}")
            st.dataframe(self.current_data.head(), use_container_width=True)
        
        # Feature analysis
        st.subheader("🔍 Feature Analysis")
        
        # Select feature for analysis
        numerical_features = [col for col in self.reference_data.select_dtypes(include=[np.number]).columns if col != 'Churn']
        selected_feature = st.selectbox("Select feature to analyze:", numerical_features)
        
        if selected_feature:
            col1, col2 = st.columns(2)
            
            with col1:
                # Distribution comparison
                fig = go.Figure()
                
                fig.add_trace(go.Histogram(
                    x=self.reference_data[selected_feature],
                    name='Reference',
                    opacity=0.7,
                    nbinsx=30
                ))
                
                fig.add_trace(go.Histogram(
                    x=self.current_data[selected_feature],
                    name='Current',
                    opacity=0.7,
                    nbinsx=30
                ))
                
                fig.update_layout(
                    title=f'Distribution Comparison: {selected_feature}',
                    xaxis_title=selected_feature,
                    yaxis_title='Frequency',
                    barmode='overlay'
                )
                
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Statistical summary
                ref_stats = self.reference_data[selected_feature].describe()
                curr_stats = self.current_data[selected_feature].describe()
                
                stats_df = pd.DataFrame({
                    'Reference': ref_stats,
                    'Current': curr_stats,
                    'Difference': curr_stats - ref_stats
                })
                
                st.write(f"**Statistical Summary: {selected_feature}**")
                st.dataframe(stats_df, use_container_width=True)
        
        # Correlation heatmap
        st.subheader("🔥 Feature Correlations")
        
        numerical_data = self.reference_data.select_dtypes(include=[np.number])
        correlation_matrix = numerical_data.corr()
        
        fig = px.imshow(
            correlation_matrix,
            text_auto=True,
            aspect="auto",
            title="Feature Correlation Heatmap",
            color_continuous_scale='RdBu_r'
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def show_model_performance_page(self):
        """Display the model performance page."""
        st.header("🤖 Model Performance")
        
        if self.model_trainer is None:
            st.error("Models not loaded. Please check if models exist in the 'models/' directory.")
            return
        
        # Model evaluation
        st.subheader("📊 Model Evaluation Results")
        
        # Prepare test data
        X_test = self.current_data.drop('Churn', axis=1)
        y_test = self.current_data['Churn']
        
        # Evaluate models
        try:
            results = self.model_trainer.evaluate(X_test, y_test)
            
            # Create performance comparison
            results_df = pd.DataFrame(results).T
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.dataframe(results_df.round(4), use_container_width=True)
            
            with col2:
                # Performance visualization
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
                    polar=dict(
                        radialaxis=dict(
                            visible=True,
                            range=[0, 1]
                        )),
                    showlegend=True,
                    title="Model Performance Radar Chart"
                )
                
                st.plotly_chart(fig, use_container_width=True)
            
            # Best model identification
            best_model = max(results.keys(), key=lambda x: results[x]['f1_score'])
            best_f1 = results[best_model]['f1_score']
            
            st.success(f"🏆 Best Model: **{best_model.replace('_', ' ').title()}** (F1 Score: {best_f1:.4f})")
            
        except Exception as e:
            st.error(f"Error evaluating models: {str(e)}")
        
        # Feature importance (if available)
        st.subheader("🎯 Feature Importance")
        
        try:
            if hasattr(self.model_trainer.models.get('random_forest'), 'feature_importances_'):
                rf_model = self.model_trainer.models['random_forest']
                feature_names = X_test.columns
                importances = rf_model.feature_importances_
                
                importance_df = pd.DataFrame({
                    'Feature': feature_names,
                    'Importance': importances
                }).sort_values('Importance', ascending=False)
                
                fig = px.bar(
                    importance_df.head(10),
                    x='Importance',
                    y='Feature',
                    orientation='h',
                    title="Top 10 Feature Importances (Random Forest)"
                )
                
                st.plotly_chart(fig, use_container_width=True)
            
        except Exception as e:
            st.warning("Feature importance not available for current models")
    
    def show_drift_detection_page(self):
        """Display the drift detection page."""
        st.header("🔍 Data Drift Detection")
        
        # Drift simulation controls
        col1, col2, col3 = st.columns(3)
        
        with col1:
            drift_intensity = st.slider("Drift Intensity", 0.0, 0.5, 0.1, 0.05)
        
        with col2:
            st.write("")  # Spacing
            st.write("")  # Spacing
            if st.button("🔄 Simulate Drift", use_container_width=True):
                st.session_state.drift_data = simulate_drift_in_current_data(
                    self.current_data, drift_intensity=drift_intensity
                )
                st.session_state.drift_intensity = drift_intensity
        
        with col3:
            st.write("")  # Spacing
            st.write("")  # Spacing
            if st.button("🔄 Reset to Original", use_container_width=True):
                if 'drift_data' in st.session_state:
                    del st.session_state.drift_data
                st.session_state.drift_intensity = 0.0
        
        # Use drifted data if available
        current_data_to_analyze = st.session_state.get('drift_data', self.current_data)
        current_intensity = st.session_state.get('drift_intensity', 0.0)
        
        st.info(f"📊 Current Analysis: {'Drifted' if current_intensity > 0 else 'Original'} Data (Intensity: {current_intensity:.1%})")
        
        # Perform drift analysis
        with st.spinner("Analyzing drift..."):
            drift_results = analyze_all_features(self.reference_data, current_data_to_analyze)
        
        # Drift summary
        st.subheader("📊 Drift Detection Summary")
        
        col1, col2, col3, col4 = st.columns(4)
        
        total_features = len(drift_results)
        drifted_features = drift_results['drift_detected'].sum()
        drift_percentage = (drifted_features / total_features) * 100
        
        with col1:
            st.metric("Total Features", total_features)
        
        with col2:
            st.metric("Drifted Features", drifted_features)
        
        with col3:
            st.metric("Drift Percentage", f"{drift_percentage:.1f}%")
        
        with col4:
            severity = "🔴 HIGH" if drift_percentage > 50 else "🟡 MEDIUM" if drift_percentage > 20 else "🟢 LOW"
            st.metric("Risk Level", severity)
        
        # Detailed drift results
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🚨 Features with Drift")
            drifted_df = drift_results[drift_results['drift_detected']].copy()
            
            if not drifted_df.empty:
                drifted_df = drifted_df.sort_values('p_value')[['feature', 'p_value', 'mean_change_pct', 'drift_severity']]
                st.dataframe(drifted_df, use_container_width=True)
            else:
                st.success("No drift detected in any features!")
        
        with col2:
            st.subheader("✅ Stable Features")
            stable_df = drift_results[~drift_results['drift_detected']].copy()
            
            if not stable_df.empty:
                stable_df = stable_df.sort_values('p_value', ascending=False)[['feature', 'p_value']].head(10)
                st.dataframe(stable_df, use_container_width=True)
            else:
                st.warning("All features show drift!")
        
        # Drift visualization
        if not drift_results.empty:
            st.subheader("📈 Drift Analysis Visualization")
            
            # Create drift score plot
            fig = go.Figure()
            
            colors = ['red' if detected else 'green' for detected in drift_results['drift_detected']]
            
            fig.add_trace(go.Bar(
                x=drift_results['feature'],
                y=-np.log10(drift_results['p_value']),  # Negative log p-value for better visualization
                marker_color=colors,
                text=[f"{'Drift' if d else 'Stable'}" for d in drift_results['drift_detected']],
                textposition='auto'
            ))
            
            fig.add_hline(y=-np.log10(0.05), line_dash="dash", line_color="red", 
                         annotation_text="Significance Threshold (p=0.05)")
            
            fig.update_layout(
                title='Feature Drift Detection Results (-log10 p-value)',
                xaxis_title='Features',
                yaxis_title='-log10(p-value)',
                xaxis_tickangle=-45,
                height=500
            )
            
            st.plotly_chart(fig, use_container_width=True)
    
    def show_predictions_page(self):
        """Display the predictions page."""
        st.header("🔮 Model Predictions")
        
        if self.model_trainer is None:
            st.error("Models not loaded. Please check if models exist in the 'models/' directory.")
            return
        
        # Sample predictions
        st.subheader("📊 Sample Predictions")
        
        sample_size = st.slider("Number of samples", 5, 20, 10)
        
        # Get sample data
        sample_data = self.current_data.head(sample_size)
        X_sample = sample_data.drop('Churn', axis=1)
        y_actual = sample_data['Churn']
        
        # Make predictions
        try:
            predictions, probabilities = self.model_trainer.predict(X_sample)
            
            # Create results dataframe
            results_df = pd.DataFrame({
                'Customer_ID': range(1, len(predictions) + 1),
                'Actual_Churn': ['Yes' if x == 1 else 'No' for x in y_actual],
                'Predicted_Churn': ['Yes' if x == 1 else 'No' for x in predictions],
                'Churn_Probability': [f"{prob[1]:.3f}" for prob in probabilities],
                'Risk_Level': ['HIGH' if prob[1] > 0.7 else 'MEDIUM' if prob[1] > 0.3 else 'LOW' 
                              for prob in probabilities],
                'Correct': ['✅' if pred == actual else '❌' 
                           for pred, actual in zip(predictions, y_actual)]
            })
            
            st.dataframe(results_df, use_container_width=True)
            
            # Accuracy metrics
            accuracy = (predictions == y_actual.values).mean()
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Sample Accuracy", f"{accuracy:.1%}")
            
            with col2:
                high_risk_count = sum(1 for prob in probabilities if prob[1] > 0.7)
                st.metric("High Risk Customers", high_risk_count)
            
            with col3:
                avg_churn_prob = np.mean([prob[1] for prob in probabilities])
                st.metric("Avg Churn Probability", f"{avg_churn_prob:.3f}")
            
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
                         annotation_text="Medium Risk Threshold")
            fig.add_vline(x=0.7, line_dash="dash", line_color="red", 
                         annotation_text="High Risk Threshold")
            
            st.plotly_chart(fig, use_container_width=True)
            
        except Exception as e:
            st.error(f"Error making predictions: {str(e)}")
    
    def run(self):
        """Run the main dashboard application."""
        # Load data and models
        self.reference_data, self.current_data, self.encoders = self.load_data()
        self.model_trainer = self.load_models()
        
        if self.reference_data is None:
            st.error("Failed to load data. Please check your data files.")
            return
        
        # Create sidebar and get navigation
        page, drift_intensity = self.create_sidebar()
        
        # Route to appropriate page
        if page == "🏠 Overview":
            self.show_overview_page()
        elif page == "📊 Data Analysis":
            self.show_data_analysis_page()
        elif page == "🤖 Model Performance":
            self.show_model_performance_page()
        elif page == "🔍 Drift Detection":
            self.show_drift_detection_page()
        elif page == "🔮 Predictions":
            self.show_predictions_page()
        
        # Footer
        st.markdown("---")
        st.markdown(
            "<div style='text-align: center; color: #666; padding: 1rem;'>"
            "🔍 AI Monitoring Dashboard | Built with Streamlit | "
            f"Last Updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
            "</div>", 
            unsafe_allow_html=True
        )

# Run the dashboard
if __name__ == "__main__":
    dashboard = AIMonitoringDashboard()
    dashboard.run()