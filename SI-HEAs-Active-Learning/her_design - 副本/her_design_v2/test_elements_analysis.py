#!/usr/bin/env python3
"""
Test script for the get_score_by_random_forest_and_shap function
"""

import sys
import os
sys.path.append(os.path.dirname(__file__))

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import shap

def test_get_score_by_random_forest_and_shap():
    """
    Test the Random Forest + SHAP implementation with sample data
    """
    # Sample data that mimics the real CSV structure
    sample_elements_list = [
        ['Cr', 'Co', 'Cu', 'Ni', 'Ir', 'Pd', 'Ru', 'Pt'],  # Sample 1
        ['Cr', 'Fe', 'Co', 'Cu', 'Ir', 'Pd', 'Ru', 'Pt'],  # Sample 2
        ['Mn', 'Cr', 'Cu', 'Ni', 'Ir', 'Pd', 'Ru', 'Pt'],  # Sample 3
        ['Mn', 'Cr', 'Co', 'Cu', 'Ir', 'Pd', 'Ru', 'Pt'],  # Sample 4
        ['Mn', 'Cr', 'Fe', 'Co', 'Ni', 'Ir', 'Pd', 'Pt'],  # Sample 5
    ]
    
    sample_performance_list = [0.3879, 0.2217, 0.1999, 0.1469, 0.1777]
    
    unique_elements = ['Cr', 'Co', 'Cu', 'Ni', 'Ir', 'Pd', 'Ru', 'Pt', 'Fe', 'Mn']
    
    # Test the function implementation
    def get_score_by_random_forest_and_shap(elements_list, performance_list, unique_elements):
        """
        Use Random Forest and SHAP to analyze element contributions to performance.
        """
        # Convert elements_list to feature matrix using one-hot encoding
        n_samples = len(elements_list)
        n_features = len(unique_elements)
        
        # Create feature matrix: each row represents an element group,
        # each column represents whether a specific element is present (1) or not (0)
        X = np.zeros((n_samples, n_features))
        
        for i, elements in enumerate(elements_list):
            for element in elements:
                if element in unique_elements:
                    element_idx = unique_elements.index(element)
                    X[i, element_idx] = 1
                    
        # Convert to numpy array for consistent handling
        y = np.array(performance_list)
        
        # Train Random Forest model
        rf_model = RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            max_depth=10,
            min_samples_split=2,
            min_samples_leaf=1
        )
        rf_model.fit(X, y)
        
        # Use SHAP to get feature importance
        # TreeExplainer is specifically designed for tree-based models like Random Forest
        explainer = shap.TreeExplainer(rf_model)
        shap_values = explainer.shap_values(X)
        
        # Calculate mean SHAP values for each element
        # Since lower performance is better, elements with negative SHAP values
        # contribute to better (lower) performance
        mean_shap_values = np.mean(shap_values, axis=0)
        
        # Create element to score mapping
        element_to_score = {}
        for i, element in enumerate(unique_elements):
            element_to_score[element] = mean_shap_values[i]
            
        return element_to_score
    
    # Run the test
    print("Testing get_score_by_random_forest_and_shap function...")
    print(f"Sample data: {len(sample_elements_list)} element groups")
    print(f"Unique elements: {unique_elements}")
    print(f"Performance range: {min(sample_performance_list):.4f} - {max(sample_performance_list):.4f}")
    print()
    
    try:
        result = get_score_by_random_forest_and_shap(sample_elements_list, sample_performance_list, unique_elements)
        
        print("Element SHAP Scores (negative values indicate better performance contribution):")
        print("-" * 70)
        for element, score in sorted(result.items(), key=lambda x: x[1]):
            print(f"{element:>2}: {score:>8.4f}")
            
        print("\nTest completed successfully!")
        return result
        
    except Exception as e:
        print(f"Error during testing: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    test_get_score_by_random_forest_and_shap()