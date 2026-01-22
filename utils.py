# Utility functions for the AI monitoring application
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt

def create_feature_distribution_plot(reference_data, current_data, feature_name):
    """Create a distribution comparison plot for a specific feature."""
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Reference Data', 'Current Data'),
        shared_yaxes=True
    )
    
    # Reference data histogram
    fig.add_trace(
        go.Histogram(x=reference_data[feature_name], name='Reference', 
                    opacity=0.7, nbinsx=30),
        row=1, col=1
    )
    
    # Current data histogram
    fig.add_trace(
        go.Histogram(x=current_data[feature_name], name='Current', 
                    opacity=0.7, nbinsx=30),
        row=1, col=2
    )
    
    fig.update_layout(
        title=f'Distribution Comparison: {feature_name}',
        showlegend=False,
        height=400
    )
    
    return fig

def create_drift_summary_plot(drift_results):
    """Create a summary plot showing drift status for all features."""
    features = list(drift_results.keys())
    drift_scores = [drift_results[feature].get('drift_score', 0) for feature in features]
    drift_detected = [drift_results[feature].get('drift_detected', False) for feature in features]
    
    colors = ['red' if detected else 'green' for detected in drift_detected]
    
    fig = go.Figure(data=go.Bar(
        x=features,
        y=drift_scores,
        marker_color=colors,
        text=[f"{'Drift' if d else 'No Drift'}" for d in drift_detected],
        textposition='auto'
    ))
    
    fig.update_layout(
        title='Feature Drift Detection Summary',
        xaxis_title='Features',
        yaxis_title='Drift Score',
        xaxis_tickangle=-45,
        height=500
    )
    
    return fig

def create_model_performance_plot(results):
    """Create a model performance comparison plot."""
    models = list(results.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
    
    fig = go.Figure()
    
    for metric in metrics:
        values = [results[model][metric] for model in models]
        fig.add_trace(go.Bar(
            name=metric.replace('_', ' ').title(),
            x=models,
            y=values
        ))
    
    fig.update_layout(
        title='Model Performance Comparison',
        xaxis_title='Models',
        yaxis_title='Score',
        barmode='group',
        height=500
    )
    
    return fig

def simulate_data_drift(original_data, drift_intensity=0.1):
    """Simulate data drift by adding noise to numerical features."""
    drifted_data = original_data.copy()
    
    numerical_columns = drifted_data.select_dtypes(include=[np.number]).columns
    
    for col in numerical_columns:
        if col != 'Churn':  # Don't modify target variable
            noise = np.random.normal(0, drift_intensity * drifted_data[col].std(), 
                                   size=len(drifted_data))
            drifted_data[col] = drifted_data[col] + noise
    
    return drifted_data

def calculate_basic_statistics(data):
    """Calculate basic statistics for the dataset."""
    stats = {
        'shape': data.shape,
        'missing_values': data.isnull().sum().sum(),
        'duplicate_rows': data.duplicated().sum(),
        'memory_usage': data.memory_usage(deep=True).sum() / 1024**2  # MB
    }
    
    return stats

def format_drift_results(drift_results):
    """Format drift detection results for display."""
    formatted_results = []
    
    for feature, result in drift_results.items():
        formatted_results.append({
            'Feature': feature,
            'Drift Detected': 'Yes' if result.get('drift_detected', False) else 'No',
            'Drift Score': f"{result.get('drift_score', 0):.4f}",
            'P-Value': f"{result.get('stattest_result', {}).get('pvalue', 0):.4f}"
        })
    
    return pd.DataFrame(formatted_results)

def create_correlation_heatmap(data):
    """Create a correlation heatmap for numerical features."""
    numerical_data = data.select_dtypes(include=[np.number])
    correlation_matrix = numerical_data.corr()
    
    fig = px.imshow(
        correlation_matrix,
        text_auto=True,
        aspect="auto",
        title="Feature Correlation Heatmap",
        color_continuous_scale='RdBu_r'
    )
    
    return fig