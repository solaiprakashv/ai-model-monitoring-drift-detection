#!/usr/bin/env python3
"""
Project Validation Script - Final Quality Assurance

This script performs comprehensive validation of the AI Monitoring & Data Drift Detection project
to ensure it's ready for deployment and meets all quality standards.

Validation Categories:
1. File Structure & Dependencies
2. Code Quality & Documentation  
3. Functionality Testing
4. Performance Validation
5. Deployment Readiness

Usage:
    python validate_project.py

Returns:
    Exit code 0 if all validations pass, 1 if any critical issues found.
"""

import os
import sys
import subprocess
import importlib
import ast
import time
from pathlib import Path
from datetime import datetime

class ProjectValidator:
    """Comprehensive project validation suite."""
    
    def __init__(self):
        self.results = {
            'file_structure': [],
            'dependencies': [],
            'code_quality': [],
            'functionality': [],
            'performance': [],
            'deployment': []
        }
        self.critical_issues = 0
        self.warnings = 0
        
    def validate_all(self):
        """Run all validation checks."""
        print("🔍 AI MONITORING PROJECT - COMPREHENSIVE VALIDATION")
        print("=" * 60)
        print(f"📅 Validation Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"📁 Project Directory: {os.getcwd()}")
        print()
        
        # Run validation categories
        self.validate_file_structure()
        self.validate_dependencies()
        self.validate_code_quality()
        self.validate_functionality()
        self.validate_performance()
        self.validate_deployment_readiness()
        
        # Generate final report
        self.generate_final_report()
        
        return self.critical_issues == 0
    
    def validate_file_structure(self):
        """Validate project file structure and required files."""
        print("📁 VALIDATING FILE STRUCTURE")
        print("-" * 30)
        
        # Required files for core functionality
        required_files = {
            'app.py': 'Main dashboard application',
            'requirements.txt': 'Python dependencies',
            'data/customer_churn.csv': 'Customer churn dataset',
            'data_preparation.py': 'Data processing module',
            'model_utils.py': 'Model utilities',
            'drift_analysis.py': 'Drift detection module',
            'README.md': 'Project documentation'
        }
        
        # Optional but recommended files
        optional_files = {
            'test_dashboard.py': 'Testing suite',
            'SETUP_INSTRUCTIONS.md': 'Setup guide',
            'DEPLOYMENT_GUIDE.md': 'Deployment guide',
            'models/': 'Trained models directory'
        }
        
        # Check required files
        for file_path, description in required_files.items():
            if os.path.exists(file_path):
                self.results['file_structure'].append(f"✅ {file_path} - {description}")
                print(f"✅ {file_path}")
            else:
                self.results['file_structure'].append(f"❌ {file_path} - MISSING (CRITICAL)")
                print(f"❌ {file_path} - MISSING (CRITICAL)")
                self.critical_issues += 1
        
        # Check optional files
        print("\nOptional files:")
        for file_path, description in optional_files.items():
            if os.path.exists(file_path):
                self.results['file_structure'].append(f"✅ {file_path} - {description}")
                print(f"✅ {file_path}")
            else:
                self.results['file_structure'].append(f"⚠️ {file_path} - Missing (recommended)")
                print(f"⚠️ {file_path} - Missing (recommended)")
                self.warnings += 1
        
        print()
    
    def validate_dependencies(self):
        """Validate Python dependencies and versions."""
        print("📦 VALIDATING DEPENDENCIES")
        print("-" * 30)
        
        # Check if requirements.txt exists and is readable
        if not os.path.exists('requirements.txt'):
            print("❌ requirements.txt not found")
            self.critical_issues += 1
            return
        
        # Read and validate requirements
        try:
            with open('requirements.txt', 'r') as f:
                requirements = f.read().strip().split('\n')
            
            required_packages = [
                'streamlit', 'pandas', 'numpy', 'scikit-learn', 
                'plotly', 'matplotlib', 'seaborn', 'joblib', 'scipy'
            ]
            
            found_packages = []
            for req in requirements:
                if req.strip() and not req.startswith('#'):
                    package_name = req.split('>=')[0].split('==')[0].strip()
                    found_packages.append(package_name)
            
            # Check each required package
            for package in required_packages:
                if package in found_packages:
                    print(f"✅ {package}")
                    self.results['dependencies'].append(f"✅ {package} - Found in requirements")
                else:
                    print(f"❌ {package} - Missing from requirements.txt")
                    self.results['dependencies'].append(f"❌ {package} - Missing (CRITICAL)")
                    self.critical_issues += 1
            
            # Test import of critical packages
            print("\nTesting package imports:")
            critical_imports = {
                'streamlit': 'Streamlit web framework',
                'pandas': 'Data manipulation',
                'numpy': 'Numerical computing',
                'sklearn': 'Machine learning (scikit-learn)',
                'plotly': 'Interactive visualizations'
            }
            
            for package, description in critical_imports.items():
                try:
                    importlib.import_module(package)
                    print(f"✅ {package} - {description}")
                    self.results['dependencies'].append(f"✅ {package} import successful")
                except ImportError:
                    print(f"❌ {package} - Import failed (CRITICAL)")
                    self.results['dependencies'].append(f"❌ {package} import failed (CRITICAL)")
                    self.critical_issues += 1
                    
        except Exception as e:
            print(f"❌ Error reading requirements.txt: {e}")
            self.critical_issues += 1
        
        print()
    
    def validate_code_quality(self):
        """Validate code quality, documentation, and best practices."""
        print("📝 VALIDATING CODE QUALITY")
        print("-" * 30)
        
        python_files = [
            'app.py', 'data_preparation.py', 'model_utils.py', 
            'drift_analysis.py', 'test_dashboard.py'
        ]
        
        for file_path in python_files:
            if os.path.exists(file_path):
                self.validate_python_file(file_path)
        
        print()
    
    def validate_python_file(self, file_path):
        """Validate individual Python file for quality."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Parse AST to check structure
            tree = ast.parse(content)
            
            # Check for docstrings
            has_module_docstring = (
                len(tree.body) > 0 and 
                isinstance(tree.body[0], ast.Expr) and 
                isinstance(tree.body[0].value, ast.Constant) and 
                isinstance(tree.body[0].value.value, str)
            )
            
            if has_module_docstring:
                print(f"✅ {file_path} - Has module docstring")
                self.results['code_quality'].append(f"✅ {file_path} - Module docstring present")
            else:
                print(f"⚠️ {file_path} - Missing module docstring")
                self.results['code_quality'].append(f"⚠️ {file_path} - Missing module docstring")
                self.warnings += 1
            
            # Check for function docstrings
            functions_with_docstrings = 0
            total_functions = 0
            
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    total_functions += 1
                    if (node.body and 
                        isinstance(node.body[0], ast.Expr) and 
                        isinstance(node.body[0].value, ast.Constant) and 
                        isinstance(node.body[0].value.value, str)):
                        functions_with_docstrings += 1
            
            if total_functions > 0:
                docstring_ratio = functions_with_docstrings / total_functions
                if docstring_ratio >= 0.8:
                    print(f"✅ {file_path} - Good function documentation ({functions_with_docstrings}/{total_functions})")
                    self.results['code_quality'].append(f"✅ {file_path} - Good documentation coverage")
                else:
                    print(f"⚠️ {file_path} - Low function documentation ({functions_with_docstrings}/{total_functions})")
                    self.results['code_quality'].append(f"⚠️ {file_path} - Low documentation coverage")
                    self.warnings += 1
            
        except Exception as e:
            print(f"❌ {file_path} - Syntax error: {e}")
            self.results['code_quality'].append(f"❌ {file_path} - Syntax error (CRITICAL)")
            self.critical_issues += 1
    
    def validate_functionality(self):
        """Validate core functionality through testing."""
        print("🧪 VALIDATING FUNCTIONALITY")
        print("-" * 30)
        
        # Run test suite if available
        if os.path.exists('test_dashboard.py'):
            try:
                print("Running test suite...")
                result = subprocess.run([sys.executable, 'test_dashboard.py'], 
                                      capture_output=True, text=True, timeout=60)
                
                if result.returncode == 0:
                    print("✅ Test suite passed")
                    self.results['functionality'].append("✅ Test suite execution successful")
                    
                    # Parse test output for pass rate
                    if "tests passed" in result.stdout:
                        print(f"✅ Test results: {result.stdout.split('tests passed')[0].split()[-1]} tests passed")
                else:
                    print(f"❌ Test suite failed (exit code: {result.returncode})")
                    self.results['functionality'].append("❌ Test suite failed (CRITICAL)")
                    self.critical_issues += 1
                    
            except subprocess.TimeoutExpired:
                print("❌ Test suite timed out")
                self.results['functionality'].append("❌ Test suite timeout (CRITICAL)")
                self.critical_issues += 1
            except Exception as e:
                print(f"❌ Error running tests: {e}")
                self.results['functionality'].append(f"❌ Test execution error: {e}")
                self.critical_issues += 1
        else:
            print("⚠️ No test suite found")
            self.results['functionality'].append("⚠️ No automated tests available")
            self.warnings += 1
        
        # Test data loading
        try:
            from data_preparation import load_and_prepare_churn_data
            reference_data, current_data, encoders = load_and_prepare_churn_data()
            
            if reference_data is not None and current_data is not None:
                print("✅ Data loading functional")
                self.results['functionality'].append("✅ Data loading works correctly")
            else:
                print("❌ Data loading failed")
                self.results['functionality'].append("❌ Data loading failed (CRITICAL)")
                self.critical_issues += 1
                
        except Exception as e:
            print(f"❌ Data loading error: {e}")
            self.results['functionality'].append(f"❌ Data loading error (CRITICAL)")
            self.critical_issues += 1
        
        print()
    
    def validate_performance(self):
        """Validate performance characteristics."""
        print("⚡ VALIDATING PERFORMANCE")
        print("-" * 30)
        
        # Test data loading performance
        try:
            start_time = time.time()
            from data_preparation import load_and_prepare_churn_data
            reference_data, current_data, encoders = load_and_prepare_churn_data()
            load_time = time.time() - start_time
            
            if load_time < 10:
                print(f"✅ Data loading performance: {load_time:.2f}s")
                self.results['performance'].append(f"✅ Data loads in {load_time:.2f}s")
            else:
                print(f"⚠️ Slow data loading: {load_time:.2f}s")
                self.results['performance'].append(f"⚠️ Slow data loading: {load_time:.2f}s")
                self.warnings += 1
                
        except Exception as e:
            print(f"❌ Performance test failed: {e}")
            self.results['performance'].append("❌ Performance test failed")
            self.critical_issues += 1
        
        # Check file sizes
        large_files = []
        for root, dirs, files in os.walk('.'):
            for file in files:
                file_path = os.path.join(root, file)
                try:
                    size_mb = os.path.getsize(file_path) / (1024 * 1024)
                    if size_mb > 100:  # Files larger than 100MB
                        large_files.append((file_path, size_mb))
                except:
                    pass
        
        if large_files:
            print("⚠️ Large files detected:")
            for file_path, size_mb in large_files:
                print(f"   {file_path}: {size_mb:.1f}MB")
                self.results['performance'].append(f"⚠️ Large file: {file_path} ({size_mb:.1f}MB)")
                self.warnings += 1
        else:
            print("✅ No oversized files detected")
            self.results['performance'].append("✅ File sizes appropriate")
        
        print()
    
    def validate_deployment_readiness(self):
        """Validate deployment readiness for Streamlit Cloud."""
        print("🚀 VALIDATING DEPLOYMENT READINESS")
        print("-" * 30)
        
        # Check for Streamlit-specific requirements
        deployment_checklist = {
            'requirements.txt': 'Dependencies file exists',
            'app.py': 'Main application file exists',
            'data/customer_churn.csv': 'Data file accessible',
        }
        
        for item, description in deployment_checklist.items():
            if os.path.exists(item):
                print(f"✅ {description}")
                self.results['deployment'].append(f"✅ {description}")
            else:
                print(f"❌ {description} - MISSING")
                self.results['deployment'].append(f"❌ {description} - MISSING (CRITICAL)")
                self.critical_issues += 1
        
        # Check for sensitive data or credentials
        sensitive_patterns = ['.env', 'credentials', 'secrets', 'password', 'api_key']
        sensitive_files = []
        
        for root, dirs, files in os.walk('.'):
            # Skip hidden directories and common ignore patterns
            dirs[:] = [d for d in dirs if not d.startswith('.') and d not in ['__pycache__', 'node_modules']]
            
            for file in files:
                file_lower = file.lower()
                if any(pattern in file_lower for pattern in sensitive_patterns):
                    sensitive_files.append(os.path.join(root, file))
        
        if sensitive_files:
            print("⚠️ Potential sensitive files detected:")
            for file_path in sensitive_files:
                print(f"   {file_path}")
                self.results['deployment'].append(f"⚠️ Potential sensitive file: {file_path}")
                self.warnings += 1
        else:
            print("✅ No sensitive files detected")
            self.results['deployment'].append("✅ No sensitive files found")
        
        # Check repository size
        total_size = 0
        file_count = 0
        for root, dirs, files in os.walk('.'):
            dirs[:] = [d for d in dirs if not d.startswith('.')]
            for file in files:
                try:
                    file_path = os.path.join(root, file)
                    total_size += os.path.getsize(file_path)
                    file_count += 1
                except:
                    pass
        
        size_mb = total_size / (1024 * 1024)
        
        if size_mb < 100:  # Streamlit Cloud has size limits
            print(f"✅ Repository size: {size_mb:.1f}MB ({file_count} files)")
            self.results['deployment'].append(f"✅ Repository size appropriate: {size_mb:.1f}MB")
        else:
            print(f"⚠️ Large repository: {size_mb:.1f}MB ({file_count} files)")
            self.results['deployment'].append(f"⚠️ Large repository: {size_mb:.1f}MB")
            self.warnings += 1
        
        print()
    
    def generate_final_report(self):
        """Generate comprehensive validation report."""
        print("📋 VALIDATION SUMMARY REPORT")
        print("=" * 60)
        
        # Calculate overall score
        total_checks = sum(len(results) for results in self.results.values())
        passed_checks = sum(1 for results in self.results.values() 
                          for result in results if result.startswith('✅'))
        
        if total_checks > 0:
            success_rate = (passed_checks / total_checks) * 100
        else:
            success_rate = 0
        
        print(f"📊 Overall Success Rate: {success_rate:.1f}% ({passed_checks}/{total_checks})")
        print(f"🚨 Critical Issues: {self.critical_issues}")
        print(f"⚠️ Warnings: {self.warnings}")
        print()
        
        # Category breakdown
        for category, results in self.results.items():
            if results:
                print(f"📂 {category.upper().replace('_', ' ')}:")
                for result in results:
                    print(f"   {result}")
                print()
        
        # Final verdict
        if self.critical_issues == 0:
            if self.warnings == 0:
                print("🎉 PROJECT VALIDATION: EXCELLENT")
                print("✅ All checks passed! Project is ready for production deployment.")
            else:
                print("👍 PROJECT VALIDATION: GOOD")
                print(f"✅ No critical issues found. {self.warnings} minor warnings to consider.")
        else:
            print("🚨 PROJECT VALIDATION: NEEDS ATTENTION")
            print(f"❌ {self.critical_issues} critical issues must be resolved before deployment.")
        
        print()
        print("🚀 NEXT STEPS:")
        if self.critical_issues == 0:
            print("   1. 🌐 Deploy to Streamlit Cloud: streamlit.io")
            print("   2. 📊 Monitor application performance")
            print("   3. 🔄 Set up continuous integration")
        else:
            print("   1. 🔧 Fix critical issues identified above")
            print("   2. 🧪 Re-run validation: python validate_project.py")
            print("   3. 📖 Review documentation for guidance")
        
        print(f"\n📅 Validation completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


def main():
    """Main validation entry point."""
    validator = ProjectValidator()
    success = validator.validate_all()
    
    # Exit with appropriate code
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()