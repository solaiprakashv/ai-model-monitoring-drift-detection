# Comprehensive drift analysis and monitoring
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

from data_preparation import load_and_prepare_churn_data, simulate_drift_in_current_data

def calculate_statistical_drift(reference_data, current_data, feature):
    """
    Calculate statistical drift for a specific feature.
    
    Args:
        reference_data (pd.DataFrame): Reference dataset
        current_data (pd.DataFrame): Current dataset
        feature (str): Feature name to analyze
        
    Returns:
        dict: Statistical drift metrics
    """
    ref_values = reference_data[feature]
    curr_values = current_data[feature]
    
    # Basic statistics
    ref_mean = ref_values.mean()
    curr_mean = curr_values.mean()
    ref_std = ref_values.std()
    curr_std = curr_values.std()
    
    # Statistical tests
    if ref_values.dtype in ['int64', 'float64']:
        # Numerical feature - use KS test
        ks_stat, ks_pvalue = stats.ks_2samp(ref_values, curr_values)
        test_name = "Kolmogorov-Smirnov"
        test_stat = ks_stat
        p_value = ks_pvalue
    else:
        # Categorical feature - use Chi-square test
        ref_counts = ref_values.value_counts()
        curr_counts = curr_values.value_counts()
        
        # Align the counts
        all_categories = set(ref_counts.index) | set(curr_counts.index)
        ref_aligned = [ref_counts.get(cat, 0) for cat in all_categories]
        curr_aligned = [curr_counts.get(cat, 0) for cat in all_categories]
        
        chi2_stat, chi2_pvalue = stats.chisquare(curr_aligned, ref_aligned)
        test_name = "Chi-square"
        test_stat = chi2_stat
        p_value = chi2_pvalue
    
    # Determine drift
    drift_threshold = 0.05  # 5% significance level
    drift_detected = p_value < drift_threshold
    
    return {
        'feature': feature,
        'ref_mean': ref_mean,
        'curr_mean': curr_mean,
        'ref_std': ref_std,
        'curr_std': curr_std,
        'mean_change_pct': ((curr_mean - ref_mean) / ref_mean * 100) if ref_mean != 0 else 0,
        'test_name': test_name,
        'test_statistic': test_stat,
        'p_value': p_value,
        'drift_detected': drift_detected,
        'drift_severity': 'HIGH' if p_value < 0.01 else 'MEDIUM' if p_value < 0.05 else 'LOW'
    }

def analyze_all_features(reference_data, current_data):
    """
    Analyze drift for all features in the dataset.
    
    Args:
        reference_data (pd.DataFrame): Reference dataset
        current_data (pd.DataFrame): Current dataset
        
    Returns:
        pd.DataFrame: Drift analysis results
    """
    print("🔬 Analyzing drift for all features...")
    
    results = []
    features_to_analyze = [col for col in reference_data.columns if col != 'Churn']
    
    for feature in features_to_analyze:
        if feature in current_data.columns:
            result = calculate_statistical_drift(reference_data, current_data, feature)
            results.append(result)
    
    return pd.DataFrame(results)

def create_drift_summary_report(drift_results):
    """
    Create a comprehensive drift summary report.
    
    Args:
        drift_results (pd.DataFrame): Drift analysis results
    """
    print("\n" + "="*70)
    print("📊 COMPREHENSIVE DRIFT ANALYSIS REPORT")
    print("="*70)
    
    # Overall summary
    total_features = len(drift_results)
    drifted_features = drift_results['drift_detected'].sum()
    drift_percentage = (drifted_features / total_features) * 100
    
    print(f"📈 OVERALL SUMMARY:")
    print(f"  Total Features Analyzed: {total_features}")
    print(f"  Features with Drift: {drifted_features}")
    print(f"  Drift Percentage: {drift_percentage:.1f}%")
    
    # Severity breakdown
    severity_counts = drift_results['drift_severity'].value_counts()
    print(f"\n🚨 DRIFT SEVERITY BREAKDOWN:")
    for severity, count in severity_counts.items():
        print(f"  {severity}: {count} features")
    
    # Top drifted features
    drifted_df = drift_results[drift_results['drift_detected']].copy()
    if not drifted_df.empty:
        drifted_df = drifted_df.sort_values('p_value')
        
        print(f"\n🔥 TOP DRIFTED FEATURES:")
        print("-" * 50)
        for _, row in drifted_df.head(5).iterrows():
            print(f"  {row['feature']}:")
            print(f"    P-value: {row['p_value']:.6f}")
            print(f"    Mean change: {row['mean_change_pct']:+.2f}%")
            print(f"    Severity: {row['drift_severity']}")
            print()
    
    # Stable features
    stable_df = drift_results[~drift_results['drift_detected']].copy()
    if not stable_df.empty:
        stable_df = stable_df.sort_values('p_value', ascending=False)
        
        print(f"✅ MOST STABLE FEATURES:")
        print("-" * 30)
        for _, row in stable_df.head(3).iterrows():
            print(f"  {row['feature']}: p-value = {row['p_value']:.4f}")

def compare_distributions(reference_data, current_data, feature):
    """
    Compare distributions of a specific feature.
    
    Args:
        reference_data (pd.DataFrame): Reference dataset
        current_data (pd.DataFrame): Current dataset
        feature (str): Feature to compare
    """
    print(f"\n📊 DISTRIBUTION COMPARISON: {feature}")
    print("-" * 40)
    
    ref_values = reference_data[feature]
    curr_values = current_data[feature]
    
    if ref_values.dtype in ['int64', 'float64']:
        # Numerical feature
        print(f"Reference - Mean: {ref_values.mean():.3f}, Std: {ref_values.std():.3f}")
        print(f"Current   - Mean: {curr_values.mean():.3f}, Std: {curr_values.std():.3f}")
        
        # Percentiles
        ref_percentiles = np.percentile(ref_values, [25, 50, 75])
        curr_percentiles = np.percentile(curr_values, [25, 50, 75])
        
        print(f"Reference - Q1: {ref_percentiles[0]:.2f}, Median: {ref_percentiles[1]:.2f}, Q3: {ref_percentiles[2]:.2f}")
        print(f"Current   - Q1: {curr_percentiles[0]:.2f}, Median: {curr_percentiles[1]:.2f}, Q3: {curr_percentiles[2]:.2f}")
    
    else:
        # Categorical feature
        print("Reference distribution:")
        ref_dist = ref_values.value_counts(normalize=True).sort_index()
        for cat, pct in ref_dist.items():
            print(f"  {cat}: {pct:.3f}")
        
        print("Current distribution:")
        curr_dist = curr_values.value_counts(normalize=True).sort_index()
        for cat, pct in curr_dist.items():
            print(f"  {cat}: {pct:.3f}")

def main():
    """
    Main function to run comprehensive drift analysis.
    """
    print("🔍 COMPREHENSIVE DRIFT ANALYSIS PIPELINE")
    print("="*50)
    
    # Load data
    print("📊 Loading datasets...")
    reference_data, current_data, _ = load_and_prepare_churn_data()
    
    print(f"Reference data: {reference_data.shape}")
    print(f"Current data: {current_data.shape}")
    
    # Create scenarios with different drift intensities
    scenarios = [
        ("No Drift", current_data, 0.0),
        ("Low Drift", simulate_drift_in_current_data(current_data, 0.05), 0.05),
        ("Medium Drift", simulate_drift_in_current_data(current_data, 0.15), 0.15),
        ("High Drift", simulate_drift_in_current_data(current_data, 0.30), 0.30)
    ]
    
    for scenario_name, scenario_data, drift_intensity in scenarios:
        print(f"\n🎯 SCENARIO: {scenario_name} (Intensity: {drift_intensity:.0%})")
        print("="*60)
        
        # Analyze drift
        drift_results = analyze_all_features(reference_data, scenario_data)
        
        # Create summary report
        create_drift_summary_report(drift_results)
        
        # Show detailed comparison for top drifted feature
        if drift_results['drift_detected'].any():
            top_drifted = drift_results[drift_results['drift_detected']].iloc[0]
            compare_distributions(reference_data, scenario_data, top_drifted['feature'])
    
    print(f"\n✅ Comprehensive drift analysis completed!")
    print(f"📋 Analyzed {len(drift_results)} features across 4 scenarios")

if __name__ == "__main__":
    main()