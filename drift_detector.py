# Data drift and prediction drift detection using Evidently AI
import pandas as pd
import numpy as np
from evidently import ColumnMapping
from evidently.report import Report
from evidently.metric_suite import MetricSuite
from evidently.metrics import DatasetDriftMetric, DatasetMissingValuesMetric, ColumnDriftMetric
from evidently.test_suite import TestSuite
from evidently.tests import TestNumberOfColumnsWithMissingValues, TestNumberOfRowsWithMissingValues
from evidently.tests import TestColumnDrift, TestShareOfMissingValues
import os
import config

class DriftDetector:
    """Handles data drift and prediction drift detection using Evidently AI."""
    
    def __init__(self, feature_columns, target_column='Churn'):
        self.feature_columns = feature_columns
        self.target_column = target_column
        self.column_mapping = ColumnMapping()
        self.column_mapping.target = target_column
        self.column_mapping.prediction = 'prediction'
        self.column_mapping.numerical_features = self._get_numerical_features()
        self.column_mapping.categorical_features = self._get_categorical_features()
    
    def _get_numerical_features(self):
        """Identify numerical features from the dataset."""
        # Based on the customer churn dataset structure
        numerical_features = ['tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen']
        return [col for col in numerical_features if col in self.feature_columns]
    
    def _get_categorical_features(self):
        """Identify categorical features from the dataset."""
        categorical_features = [col for col in self.feature_columns 
                              if col not in self._get_numerical_features()]
        return categorical_features
    
    def detect_data_drift(self, reference_data, current_data):
        """Detect data drift between reference and current datasets."""
        # Create data drift report
        data_drift_report = Report(metrics=[
            DatasetDriftMetric(),
            DatasetMissingValuesMetric(),
        ])
        
        data_drift_report.run(
            reference_data=reference_data,
            current_data=current_data,
            column_mapping=self.column_mapping
        )
        
        # Save report
        report_path = os.path.join(config.REPORTS_PATH, "data_drift_report.html")
        data_drift_report.save_html(report_path)
        
        # Extract drift results
        drift_results = data_drift_report.as_dict()
        
        return {
            'dataset_drift': drift_results['metrics'][0]['result']['dataset_drift'],
            'drift_share': drift_results['metrics'][0]['result']['drift_share'],
            'number_of_drifted_columns': drift_results['metrics'][0]['result']['number_of_drifted_columns'],
            'report_path': report_path
        }
    
    def detect_column_drift(self, reference_data, current_data, column_name):
        """Detect drift for a specific column."""
        column_drift_report = Report(metrics=[
            ColumnDriftMetric(column_name=column_name)
        ])
        
        column_drift_report.run(
            reference_data=reference_data,
            current_data=current_data,
            column_mapping=self.column_mapping
        )
        
        drift_results = column_drift_report.as_dict()
        return drift_results['metrics'][0]['result']
    
    def detect_prediction_drift(self, reference_data, current_data):
        """Detect prediction drift between reference and current predictions."""
        if 'prediction' not in reference_data.columns or 'prediction' not in current_data.columns:
            raise ValueError("Both datasets must contain 'prediction' column")
        
        prediction_drift_report = Report(metrics=[
            ColumnDriftMetric(column_name='prediction')
        ])
        
        prediction_drift_report.run(
            reference_data=reference_data,
            current_data=current_data,
            column_mapping=self.column_mapping
        )
        
        # Save report
        report_path = os.path.join(config.REPORTS_PATH, "prediction_drift_report.html")
        prediction_drift_report.save_html(report_path)
        
        drift_results = prediction_drift_report.as_dict()
        
        return {
            'prediction_drift': drift_results['metrics'][0]['result']['drift_detected'],
            'drift_score': drift_results['metrics'][0]['result']['drift_score'],
            'report_path': report_path
        }
    
    def run_data_quality_tests(self, reference_data, current_data):
        """Run data quality tests to identify issues."""
        data_quality_suite = TestSuite(tests=[
            TestNumberOfColumnsWithMissingValues(),
            TestNumberOfRowsWithMissingValues(),
            TestShareOfMissingValues(),
        ])
        
        data_quality_suite.run(
            reference_data=reference_data,
            current_data=current_data,
            column_mapping=self.column_mapping
        )
        
        # Save test results
        test_path = os.path.join(config.REPORTS_PATH, "data_quality_tests.html")
        data_quality_suite.save_html(test_path)
        
        return {
            'test_results': data_quality_suite.as_dict(),
            'test_path': test_path
        }
    
    def create_drift_dashboard_data(self, reference_data, current_data):
        """Create comprehensive drift analysis for dashboard visualization."""
        results = {}
        
        # Overall data drift
        results['data_drift'] = self.detect_data_drift(reference_data, current_data)
        
        # Individual column drift analysis
        results['column_drift'] = {}
        for column in self.feature_columns:
            if column in reference_data.columns and column in current_data.columns:
                results['column_drift'][column] = self.detect_column_drift(
                    reference_data, current_data, column
                )
        
        # Data quality tests
        results['data_quality'] = self.run_data_quality_tests(reference_data, current_data)
        
        return results