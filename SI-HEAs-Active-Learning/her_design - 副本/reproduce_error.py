"""
Script to reproduce the AttributeError in genetic.py
This script simulates the minimal setup needed to trigger the error
"""

import sys
import os

# Add the her_design_v2 directory to the path
her_design_v2_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'her_design_v2')
sys.path.insert(0, her_design_v2_path)

# Mock the required modules that might not be available
class MockConfig:
    def __init__(self):
        self.elements = ["Ir", "Mn", "Cr", "Fe", "Co"]

class MockModel:
    def predict(self, X):
        import numpy as np
        return np.array([0.5])  # Mock prediction

class MockDataModelUtils:
    @staticmethod
    def load_theo_exp_model(config, model_idx):
        return MockModel()

# Patch the imports
sys.modules['cuspy'] = type(sys)('cuspy')
sys.modules['cuspy.config_utils'] = type(sys)('cuspy.config_utils')
sys.modules['her_design_v2'] = type(sys)('her_design_v2')
sys.modules['her_design_v2.data_model_utils'] = type(sys)('her_design_v2.data_model_utils')

sys.modules['cuspy'].ConfigUtils = type('ConfigUtils', (), {})()
sys.modules['her_design_v2.data_model_utils'].DataModelUtils = MockDataModelUtils

# Now import the GeneticOptimizer
from genetic import GeneticOptimizer

def test_reproduce_error():
    """Test to reproduce the AttributeError"""
    try:
        # Create mock config
        mock_config = MockConfig()
        
        # Create optimizer
        optimizer = GeneticOptimizer(mock_config)
        
        # Try to run the optimization - this should trigger the error
        print("Attempting to run optimization...")
        result = optimizer.optimize_deap()
        print(f"Unexpected success: {result}")
        
    except AttributeError as e:
        print(f"✓ Successfully reproduced the error: {e}")
        if "'list' object has no attribute 'fitness'" in str(e):
            print("✓ This is the exact error we're trying to fix")
            return True
        else:
            print("✗ Different AttributeError than expected")
            return False
    except Exception as e:
        print(f"✗ Unexpected error type: {type(e).__name__}: {e}")
        return False

if __name__ == "__main__":
    print("Testing genetic algorithm error reproduction...")
    test_reproduce_error()