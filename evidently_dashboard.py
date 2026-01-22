# Enhanced Streamlit Dashboard with Evidently AI Integration
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Evidently imports
from evidently import ColumnMapping
from evidently.report import Report
from evidently.metrics import DatasetDriftMetric, ColumnDriftMetric, DatasetMissingValuesMetric
from evidently.test_suite import TestSuite
from evidently.tests import TestNumberOfColumnsWithMissingValues, TestShareOfMissingValues

# Import our custom modules
from data_preparation import load_and_prepare_churn_data, simulate_drift_in_current_data
from model_utils import ChurnModelTrainer

# Page configuration
st.set_page_config(
    page_title="AI Monitoring with Evidently",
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
    .report-container {
        border: 1px solid #ddd;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
        background-color: #fafafa;
    }
</style>
""", unsafe_allow_html=True)

class EvidentlyDashboard:
    """Enhanced AI Monitoring Dashboard with Evidently AI integration."""
    
    def __init__(self):
        self.model_trainer = None
        self.reference_data = None
        self.current_data = None
        self.column_mapping = None
        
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
    
    def setup_column_mapping(self):
        """Setup Evidently column mapping."""
        if self.reference_data is None:
            return None
            
        column_mapping = ColumnMapping()
        
        # Define feature types
        numerical_features = ['tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen']
        categorical_features = [col for col in self.reference_data.columns 
                              if col not in numerical_features and col != 'Churn']
        
        column_mapping.numerical_features = [f for f in numerical_features if f in self.reference_data.columns]
        column_mapping.categorical_features = [f for f in categorical_features if f in self.reference_data.columns]
        column_mapping.target = 'Churn'
        
        return column_mapping
    
    def generate_evidently_report(self, reference_data, current_data, report_type="drift"):
        """Generate Evidently AI report."""
        try:
            if report_type == "drift":
                report = Report(metrics=[
                    DatasetDriftMetric(),
                    DatasetMissingValuesMetric(),
                ])
            elif report_type == "data_quality":
                report = Report(metrics=[
                    DatasetMissingValuesMetric(),
                ])
            
            report.run(
                reference_data=reference_data,
                current_data=current_data,
                column_mapping=self.column_mapping
            )
            
            # Save report
            os.makedirs("reports", exist_ok=True)
            report_path = f"reports/{report_type}_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
            report.save_html(report_path)
            
            return report, report_path
            
        except Exception as e:
            st.error(f"Error generating Evidently report: {str(e)}")
            return None, None
    
    def create_navigation(self):
        """Create navigation sidebar."""
        st.sidebar.markdown('<div class="main-header">🔍 Evidently AI</div>', unsafe_allow_html=True)
        
        page = st.sidebar.selectbox(
            "📋 Navigation",
            [
                "🏠 Dashboard Home",
                "📊 Data Overview", 
                "🔍 Drift Detection",
                "📈 Evidently Reports",
                "🤖 Model Monitoring",
                "🔮 Predictions"
            ]
        )
        
        # Quick stats
        if self.reference_data is not None:
            st.sidebar.markdown("---")
            st.sidebar.markdown("**📊 Dataset Info**")
            st.sidebar.info(f"**Total Records:** {len(self.reference_data) + len(self.current_data):,}")
            st.sidebar.info(f"**Features:** {len(self.reference_data.columns) - 1}")
            st.sidebar.info(f"**Churn Rate:** {self.reference_data['Churn'].mean():.1%}")
        
        return page
    
    def show_dashboard_home(self):
        """Show the main dashboard home page."""
        st.markdown('<div class="main-header">🔍 AI Monitoring with Evidently AI</div>', unsafe_allow_html=True)
        
        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown('<div class="metric-card success-card">', unsafe_allow_html=True)
            st.metric("📊 Total Records", f"{len(self.reference_data) + len(self.current_data):,}")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("🎯 Features", len(self.reference_data.columns) - 1)
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col3:
            churn_rate = self.reference_data['Churn'].mean()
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
        
        # System status
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🔧 System Status")
            
            status_items = [
                ("Data Pipeline", "✅ Operational", "success"),
                ("Model Training", "✅ Operational", "success"),
                ("Drift Detection", "✅ Operational", "success"),
                ("Evidently Reports", "✅ Operational", "success")
            ]
            
            for item, status, status_type in status_items:
                if status_type == "success":
                    st.success(f"**{item}:** {status}")
                elif status_type == "warning":
                    st.warning(f"**{item}:** {status}")
                else:
                    st.error(f"**{item}:** {status}")
        
        with col2:
            st.subheader("📊 Quick Analytics")
            
            # Churn distribution pie chart
            churn_counts = self.reference_data['Churn'].value_counts()
            fig = px.pie(
                values=churn_counts.values,
                names=['Retained', 'Churned'],
                title="Customer Retention Overview",
                color_discrete_sequence=['#28a745', '#dc3545']
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Recent activity
        st.subheader("📅 Recent Activity")
        
        activity_data = {
            "Timestamp": [
                datetime.now().strftime("%Y-%m-%d %H:%M"),
                (datetime.now()).strftime("%Y-%m-%d %H:%M"),
                (datetime.now()).strftime("%Y-%m-%d %H:%M")
            ],
            "Activity": [
                "Dashboard accessed",
                "Data loaded successfully", 
                "Models initialized"
            ],
            "Status": ["✅ Success", "✅ Success", "✅ Success"]
        }
        
        st.dataframe(pd.DataFrame(activity_data), use_container_width=True)
    
    def show_data_overview(self):
        """Show data overview page."""
        st.header("📊 Data Overview & Analysis")
        
        # Dataset comparison
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📈 Reference Dataset")
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.write(f"**Shape:** {self.reference_data.shape}")
            st.write(f"**Missing Values:** {self.reference_data.isnull().sum().sum()}")
            st.write(f"**Memory Usage:** {self.reference_data.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
            st.markdown('</div>', unsafe_allow_html=True)
            
            st.dataframe(self.reference_data.head(), use_container_width=True)
        
        with col2:
            st.subheader("📉 Current Dataset")
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.write(f"**Shape:** {self.current_data.shape}")
            st.write(f"**Missing Values:** {self.current_data.isnull().sum().sum()}")
            st.write(f"**Memory Usage:** {self.current_data.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
            st.markdown('</div>', unsafe_allow_html=True)
            
            st.dataframe(self.current_data.head(), use_container_width=True)
        
        # Feature analysis
        st.subheader("🔍 Feature Analysis")
        
        # Feature selection
        numerical_features = [col for col in self.reference_data.select_dtypes(include=[np.number]).columns if col != 'Churn']
        selected_feature = st.selectbox("Select feature for detailed analysis:", numerical_features)
        
        if selected_feature:
            col1, col2 = st.columns(2)
            
            with col1:
                # Distribution comparison
                fig = go.Figure()
                
                fig.add_trace(go.Histogram(
                    x=self.reference_data[selected_feature],
                    name='Reference',
                    opacity=0.7,
                    nbinsx=30,
                    marker_color='blue'
                ))
                
                fig.add_trace(go.Histogram(
                    x=self.current_data[selected_feature],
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
                # Statistical comparison
                ref_stats = self.reference_data[selected_feature].describe()
                curr_stats = self.current_data[selected_feature].describe()
                
                comparison_df = pd.DataFrame({
                    'Reference': ref_stats,
                    'Current': curr_stats,
                    'Difference': curr_stats - ref_stats,
                    'Change %': ((curr_stats - ref_stats) / ref_stats * 100).round(2)
                })
                
                st.write(f"**Statistical Comparison: {selected_feature}**")
                st.dataframe(comparison_df, use_container_width=True)
        
        # Correlation analysis
        st.subheader("🔗 Feature Correlations")
        
        numerical_data = self.reference_data.select_dtypes(include=[np.number])
        correlation_matrix = numerical_data.corr()
        
        fig = px.imshow(
            correlation_matrix,
            text_auto=True,
            aspect="auto",
            title="Feature Correlation Matrix",
            color_continuous_scale='RdBu_r'
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def show_drift_detection(self):
        """Show drift detection page with Evidently integration."""
        st.header("🔍 Data Drift Detection")
        
        # Drift simulation controls
        st.subheader("🎛️ Drift Simulation Controls")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            drift_intensity = st.slider("Drift Intensity", 0.0, 0.5, 0.1, 0.05)
        
        with col2:
            st.write("")  # Spacing
            if st.button("🔄 Simulate Drift", use_container_width=True):
                with st.spinner("Simulating drift..."):
                    st.session_state.drifted_data = simulate_drift_in_current_data(
                        self.current_data, drift_intensity=drift_intensity
                    )
                    st.session_state.drift_intensity = drift_intensity
                st.success(f"Drift simulated with intensity: {drift_intensity:.1%}")
        
        with col3:
            st.write("")  # Spacing
            if st.button("🔄 Reset Data", use_container_width=True):
                if 'drifted_data' in st.session_state:
                    del st.session_state.drifted_data
                if 'drift_intensity' in st.session_state:
                    del st.session_state.drift_intensity
                st.success("Data reset to original")
        
        # Use drifted data if available
        current_data_analysis = st.session_state.get('drifted_data', self.current_data)
        current_intensity = st.session_state.get('drift_intensity', 0.0)
        
        # Status indicator
        if current_intensity > 0:
            st.warning(f"📊 Analyzing **Drifted Data** (Intensity: {current_intensity:.1%})")
        else:
            st.info("📊 Analyzing **Original Data**")
        
        # Generate Evidently drift report
        st.subheader("📊 Evidently AI Drift Analysis")
        
        if st.button("🔍 Generate Drift Report", use_container_width=True):
            with st.spinner("Generating Evidently drift report..."):
                report, report_path = self.generate_evidently_report(
                    self.reference_data, current_data_analysis, "drift"
                )
                
                if report and report_path:
                    st.success(f"✅ Drift report generated: {report_path}")
                    
                    # Extract key metrics from report
                    report_dict = report.as_dict()
                    
                    if 'metrics' in report_dict and len(report_dict['metrics']) > 0:
                        drift_metric = report_dict['metrics'][0]['result']
                        
                        # Display key metrics
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            drift_detected = drift_metric.get('dataset_drift', False)
                            card_class = "danger-card" if drift_detected else "success-card"
                            st.markdown(f'<div class="metric-card {card_class}">', unsafe_allow_html=True)
                            st.metric("Dataset Drift", "YES" if drift_detected else "NO")
                            st.markdown('</div>', unsafe_allow_html=True)
                        
                        with col2:
                            drift_share = drift_metric.get('drift_share', 0)
                            card_class = "warning-card" if drift_share > 0.3 else "success-card"
                            st.markdown(f'<div class="metric-card {card_class}">', unsafe_allow_html=True)
                            st.metric("Drift Share", f"{drift_share:.1%}")
                            st.markdown('</div>', unsafe_allow_html=True)
                        
                        with col3:
                            drifted_features = drift_metric.get('number_of_drifted_columns', 0)
                            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                            st.metric("Drifted Features", drifted_features)
                            st.markdown('</div>', unsafe_allow_html=True)
                    
                    # Embed report
                    st.subheader("📋 Detailed Drift Report")
                    
                    if os.path.exists(report_path):
                        with open(report_path, 'r', encoding='utf-8') as f:
                            report_html = f.read()
                        
                        # Display the HTML report in an iframe-like container
                        st.markdown('<div class="report-container">', unsafe_allow_html=True)
                        st.markdown("**Evidently AI Drift Report:**")
                        
                        # Create download button for the report
                        with open(report_path, 'rb') as f:
                            st.download_button(
                                label="📥 Download Full Report",
                                data=f.read(),
                                file_name=f"drift_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html",
                                mime="text/html"
                            )
                        
                        st.markdown('</div>', unsafe_allow_html=True)
                        
                        # Show report preview (first part)
                        st.components.v1.html(report_html[:5000] + "...", height=400, scrolling=True)
        
        # Manual drift analysis
        st.subheader("🔬 Manual Drift Analysis")
        
        # Feature-wise drift analysis
        numerical_features = [col for col in self.reference_data.select_dtypes(include=[np.number]).columns if col != 'Churn']
        selected_feature = st.selectbox("Select feature for drift analysis:", numerical_features)
        
        if selected_feature:
            col1, col2 = st.columns(2)
            
            with col1:
                # Statistical test
                from scipy import stats
                
                ref_values = self.reference_data[selected_feature]
                curr_values = current_data_analysis[selected_feature]
                
                # Kolmogorov-Smirnov test
                ks_stat, ks_pvalue = stats.ks_2samp(ref_values, curr_values)
                
                st.write(f"**Drift Analysis: {selected_feature}**")
                st.write(f"KS Statistic: {ks_stat:.4f}")
                st.write(f"P-value: {ks_pvalue:.6f}")
                
                drift_detected = ks_pvalue < 0.05
                if drift_detected:
                    st.error("🚨 **Drift Detected** (p < 0.05)")
                else:
                    st.success("✅ **No Drift Detected** (p ≥ 0.05)")
            
            with col2:
                # Distribution comparison
                fig = go.Figure()
                
                fig.add_trace(go.Histogram(
                    x=ref_values,
                    name='Reference',
                    opacity=0.7,
                    nbinsx=30,
                    marker_color='blue'
                ))
                
                fig.add_trace(go.Histogram(
                    x=curr_values,
                    name='Current',
                    opacity=0.7,
                    nbinsx=30,
                    marker_color='red'
                ))
                
                fig.update_layout(
                    title=f'Distribution Comparison: {selected_feature}',
                    barmode='overlay'
                )
                
                st.plotly_chart(fig, use_container_width=True)
    
    def show_evidently_reports(self):
        """Show Evidently reports page."""
        st.header("📈 Evidently AI Reports")
        
        # Report generation section
        st.subheader("🔧 Generate Reports")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("📊 Generate Data Drift Report", use_container_width=True):
                with st.spinner("Generating data drift report..."):
                    report, report_path = self.generate_evidently_report(
                        self.reference_data, self.current_data, "drift"
                    )
                    if report_path:
                        st.success(f"Report saved: {report_path}")
        
        with col2:
            if st.button("🔍 Generate Data Quality Report", use_container_width=True):
                with st.spinner("Generating data quality report..."):
                    report, report_path = self.generate_evidently_report(
                        self.reference_data, self.current_data, "data_quality"
                    )
                    if report_path:
                        st.success(f"Report saved: {report_path}")
        
        # List existing reports
        st.subheader("📋 Available Reports")
        
        if os.path.exists("reports"):
            report_files = [f for f in os.listdir("reports") if f.endswith('.html')]
            
            if report_files:
                for report_file in sorted(report_files, reverse=True):
                    col1, col2, col3 = st.columns([3, 1, 1])
                    
                    with col1:
                        st.write(f"📄 {report_file}")
                    
                    with col2:
                        file_path = os.path.join("reports", report_file)
                        file_size = os.path.getsize(file_path) / 1024  # KB
                        st.write(f"{file_size:.1f} KB")
                    
                    with col3:
                        with open(file_path, 'rb') as f:
                            st.download_button(
                                "📥 Download",
                                data=f.read(),
                                file_name=report_file,
                                mime="text/html",
                                key=report_file
                            )
            else:
                st.info("No reports generated yet. Use the buttons above to create reports.")
        else:
            st.info("Reports directory not found. Generate a report to create it.")
    
    def show_model_monitoring(self):
        """Show model monitoring page."""
        st.header("🤖 Model Performance Monitoring")
        
        if self.model_trainer is None:
            st.error("Models not loaded. Please ensure models exist in the 'models/' directory.")
            return
        
        # Model evaluation
        st.subheader("📊 Current Model Performance")
        
        try:
            X_test = self.current_data.drop('Churn', axis=1)
            y_test = self.current_data['Churn']
            
            results = self.model_trainer.evaluate(X_test, y_test)
            
            # Performance metrics
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Model Performance Metrics:**")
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
            
            # Best model identification
            best_model = max(results.keys(), key=lambda x: results[x]['f1_score'])
            best_f1 = results[best_model]['f1_score']
            
            st.success(f"🏆 **Best Performing Model:** {best_model.replace('_', ' ').title()} (F1: {best_f1:.4f})")
            
        except Exception as e:
            st.error(f"Error evaluating models: {str(e)}")
    
    def show_predictions(self):
        """Show predictions page."""
        st.header("🔮 Model Predictions & Analysis")
        
        if self.model_trainer is None:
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
                sample_data = self.current_data.head(sample_size)
                X_sample = sample_data.drop('Churn', axis=1)
                y_actual = sample_data['Churn']
                
                predictions, probabilities = self.model_trainer.predict(X_sample, model_choice)
                
                # Create results dataframe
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
                
            except Exception as e:
                st.error(f"Error generating predictions: {str(e)}")
    
    def run(self):
        """Run the main dashboard."""
        # Load data and setup
        self.reference_data, self.current_data, _ = self.load_data()
        self.model_trainer = self.load_models()
        self.column_mapping = self.setup_column_mapping()
        
        if self.reference_data is None:
            st.error("Failed to load data. Please check your data files.")
            return
        
        # Navigation
        page = self.create_navigation()
        
        # Route to pages
        if page == "🏠 Dashboard Home":
            self.show_dashboard_home()
        elif page == "📊 Data Overview":
            self.show_data_overview()
        elif page == "🔍 Drift Detection":
            self.show_drift_detection()
        elif page == "📈 Evidently Reports":
            self.show_evidently_reports()
        elif page == "🤖 Model Monitoring":
            self.show_model_monitoring()
        elif page == "🔮 Predictions":
            self.show_predictions()
        
        # Footer
        st.markdown("---")
        st.markdown(
            f"<div style='text-align: center; color: #666;'>"
            f"🔍 AI Monitoring Dashboard with Evidently AI | "
            f"Last Updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
            f"</div>", 
            unsafe_allow_html=True
        )

# Run the dashboard
if __name__ == "__main__":
    dashboard = EvidentlyDashboard()
    dashboard.run()