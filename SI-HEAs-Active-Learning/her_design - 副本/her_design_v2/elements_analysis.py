
import re

import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import shap
from cuspy import ConfigUtils


class ElementsAnalysis:

    def __init__(self, config):
        self.config = config

    def train_random_forest_model(self, elements_list, performance_list, unique_elements):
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

        # Step 1: Build Random Forest prediction model
        print("=== Step 1: Random Forest Model Training ===")
        rf_model = RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            max_depth=10,
            min_samples_split=2,
            min_samples_leaf=1
        )
        rf_model.fit(X, y)

        # Calculate and output R² score
        rf_predictions = rf_model.predict(X)
        rf_r2 = r2_score(y, rf_predictions)
        print(f"Random Forest R² Score: {rf_r2:.4f}")

        min_v = min(min(y), min(performance_list))
        max_v = max(max(y), max(performance_list))

        plt.figure(figsize=(10, 10), dpi=300)
        plt.title(f"Random Forest Model Performance\n"
                  f"Input: An array with a length of 10, used to record existing elements, such as 1111111100\n"
                  f"Output: rate_limiting_barrier\n"
                  f"Elements: {', '.join(unique_elements)}")
        plt.scatter(y, rf_predictions, label=f"R2 = {rf_r2:.2f}")
        plt.plot([min_v, max_v], [min_v, max_v])
        plt.xlim([min_v, max_v])
        plt.ylim([min_v, max_v])
        plt.xlabel("Actual")
        plt.ylabel("Predicted")
        plt.legend()
        plt.show()
        return X, y, rf_model, rf_r2

    def get_score_by_random_forest_and_shap(self, elements_list, performance_list, unique_elements):
        """
        Analyze element contributions to performance using Random Forest, SHAP, and Linear Regression baseline.
        
        Process:
        1. Build Random Forest prediction model and calculate R² score
        2. Apply SHAP analysis to explain model predictions
        3. Add linear regression as baseline comparison
        
        Args:
            elements_list: List of 45 element groups, each containing 8 elements
            performance_list: List of 45 performance values (lower is better)
            unique_elements: List of all unique elements involved
            
        Returns:
            dict: Contains element scores from both Random Forest SHAP and Linear Regression analysis
        """
        X, y, rf_model, rf_r2 = self.train_random_forest_model(elements_list, performance_list, unique_elements)
        
        # Step 2: Apply SHAP analysis to explain model predictions
        print("=== Step 2: SHAP Analysis for Model Interpretation ===")
        # TreeExplainer is specifically designed for tree-based models like Random Forest
        explainer = shap.TreeExplainer(rf_model)
        shap_values = explainer.shap_values(X)
        
        # Calculate mean SHAP values for each element
        # Since lower performance is better, elements with negative SHAP values
        # contribute to better (lower) performance
        mean_shap_values = np.mean(shap_values, axis=0)
        
        # Create element to SHAP score mapping
        rf_element_scores = {}
        for i, element in enumerate(unique_elements):
            rf_element_scores[element] = mean_shap_values[i]
        print("SHAP analysis completed.")
        print()
        
        # Step 3: Linear regression as baseline comparison
        print("=== Step 3: Linear Regression Baseline Comparison ===")
        lr_model = LinearRegression()
        lr_model.fit(X, y)
        
        # Calculate R² score for linear regression
        lr_predictions = lr_model.predict(X)
        lr_r2 = r2_score(y, lr_predictions)
        print(f"Linear Regression R² Score: {lr_r2:.4f}")
        
        # Get coefficients from linear regression (these represent direct feature importance)
        lr_coefficients = lr_model.coef_
        
        # Create element to coefficient mapping
        lr_element_scores = {}
        for i, element in enumerate(unique_elements):
            lr_element_scores[element] = lr_coefficients[i]
        print("Linear regression baseline analysis completed.")
        print()
        
        # Return comprehensive results
        results = {
            'rf_r2_score': rf_r2,
            'lr_r2_score': lr_r2,
            'rf_shap_scores': rf_element_scores,
            'lr_coefficients': lr_element_scores
        }
        
        return results

    def analyze_synergistic_effects(self, elements_list, performance_list, unique_elements, top_n=10):
        """
        Analyze synergistic effects between elements using SHAP interaction values.
        
        Args:
            elements_list: List of element groups
            performance_list: List of performance values 
            unique_elements: List of all unique elements
            top_n: Number of top interactions to return
            
        Returns:
            dict: Contains synergistic interaction analysis results
        """
        print("=== Step 4: Synergistic Effects Analysis ===")
        
        # Convert elements_list to feature matrix using one-hot encoding
        n_samples = len(elements_list)
        n_features = len(unique_elements)
        
        X = np.zeros((n_samples, n_features))
        
        for i, elements in enumerate(elements_list):
            for element in elements:
                if element in unique_elements:
                    element_idx = unique_elements.index(element)
                    X[i, element_idx] = 1
                    
        y = np.array(performance_list)
        
        # Train Random Forest model for interaction analysis
        rf_model = RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            max_depth=10,
            min_samples_split=2,
            min_samples_leaf=1
        )
        rf_model.fit(X, y)
        
        # Calculate SHAP interaction values
        explainer = shap.TreeExplainer(rf_model)
        shap_interaction_values = explainer.shap_interaction_values(X)
        
        # Average interaction values across all samples
        mean_interaction_values = np.mean(shap_interaction_values, axis=0)
        
        # Extract synergistic interactions (off-diagonal elements)
        interactions = []
        n_elements = len(unique_elements)
        
        for i in range(n_elements):
            for j in range(i + 1, n_elements):
                interaction_strength = mean_interaction_values[i, j]
                interactions.append({
                    'element1': unique_elements[i],
                    'element2': unique_elements[j],
                    'interaction_strength': interaction_strength,
                    'interaction_type': 'Synergistic' if interaction_strength < 0 else 'Antagonistic'
                })
        
        # Sort by absolute interaction strength
        interactions.sort(key=lambda x: abs(x['interaction_strength']), reverse=True)
        
        # Display results
        print("Top Element-Element Interactions:")
        print("(Negative values indicate synergistic effects that improve performance)")
        print("-" * 90)
        print(f"{'Element 1':>8} {'Element 2':>8} {'Interaction':>12} {'Type':>15}")
        print("-" * 90)
        
        for interaction in interactions[:top_n]:
            print(f"{interaction['element1']:>8} {interaction['element2']:>8} "
                  f"{interaction['interaction_strength']:>12.6f} {interaction['interaction_type']:>15}")
        print()
        
        # Find the most synergistic pairs (most negative interactions)
        synergistic_pairs = [i for i in interactions if i['interaction_strength'] < 0]
        synergistic_pairs.sort(key=lambda x: x['interaction_strength'])
        
        print("Most Synergistic Element Pairs:")
        print("-" * 60)
        for pair in synergistic_pairs[:5]:
            print(f"{pair['element1']}-{pair['element2']}: {pair['interaction_strength']:.6f}")
        print()
        
        return {
            'all_interactions': interactions,
            'top_synergistic': synergistic_pairs[:top_n],
            'interaction_matrix': mean_interaction_values,
            'element_names': unique_elements
        }

    def get_score_by_pca_loading_analysis(self, elements_list, performance_list, unique_elements):
        """
        Analyze element contributions using PCA + Loading Analysis.
        
        Principle: Use PCA for dimensionality reduction, then analyze loading weights 
        of each element in principal components.
        
        Advantages: Can identify synergistic effects of element combinations.
        
        Args:
            elements_list: List of element groups
            performance_list: List of performance values
            unique_elements: List of all unique elements
            
        Returns:
            dict: Contains PCA analysis results including element scores and loadings
        """
        print("=== PCA + Loading Analysis Method ===")
        
        # Convert elements_list to feature matrix using one-hot encoding
        n_samples = len(elements_list)
        n_features = len(unique_elements)
        
        X = np.zeros((n_samples, n_features))
        
        for i, elements in enumerate(elements_list):
            for element in elements:
                if element in unique_elements:
                    element_idx = unique_elements.index(element)
                    X[i, element_idx] = 1
                    
        y = np.array(performance_list)
        
        # Standardize the features for PCA
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Apply PCA
        # Use enough components to explain at least 95% of variance
        pca = PCA()
        X_pca = pca.fit_transform(X_scaled)
        
        # Determine number of components needed for 95% variance
        cumsum_variance = np.cumsum(pca.explained_variance_ratio_)
        n_components_95 = np.argmax(cumsum_variance >= 0.95) + 1
        
        print(f"Total components: {len(pca.explained_variance_ratio_)}")
        print(f"Components needed for 95% variance: {n_components_95}")
        print(f"Variance explained by first {n_components_95} components: {cumsum_variance[n_components_95-1]:.4f}")
        
        # Get loadings (components) - these show how each original feature contributes to each PC
        loadings = pca.components_
        
        # Calculate correlation between each principal component and performance
        pc_performance_correlations = []
        for i in range(len(pca.explained_variance_ratio_)):
            correlation = np.corrcoef(X_pca[:, i], y)[0, 1]
            pc_performance_correlations.append(correlation)
        
        # Calculate element importance based on weighted loadings
        # Weight by variance explained and correlation with performance
        element_scores = np.zeros(n_features)
        
        for i in range(min(n_components_95, len(pc_performance_correlations))):
            # Weight by explained variance and absolute correlation with performance
            weight = pca.explained_variance_ratio_[i] * abs(pc_performance_correlations[i])
            
            # Add weighted loadings (flip sign if correlation is positive since lower performance is better)
            if pc_performance_correlations[i] > 0:
                element_scores += -weight * loadings[i, :]  # Negative because positive correlation means higher performance (worse)
            else:
                element_scores += weight * loadings[i, :]   # Positive because negative correlation means lower performance (better)
        
        # Create element to score mapping
        pca_element_scores = {}
        for i, element in enumerate(unique_elements):
            pca_element_scores[element] = element_scores[i]
        
        # Display results
        print("\nPrincipal Component Analysis Results:")
        print("-" * 70)
        for i in range(min(5, len(pca.explained_variance_ratio_))):
            print(f"PC{i+1}: {pca.explained_variance_ratio_[i]:.4f} variance, "
                  f"correlation with performance: {pc_performance_correlations[i]:>8.4f}")
        print()
        
        print("Element Scores from PCA Loading Analysis:")
        print("(Negative values indicate better performance contribution)")
        print("-" * 70)
        for element, score in sorted(pca_element_scores.items(), key=lambda x: x[1]):
            print(f"{element:>2}: {score:>8.4f}")
        print()
        
        # Identify synergistic combinations by analyzing loading patterns
        print("Top Element Combinations in Principal Components:")
        print("-" * 70)
        for i in range(min(3, n_components_95)):
            pc_loadings = loadings[i, :]
            # Get elements with highest absolute loadings in this PC
            top_indices = np.argsort(np.abs(pc_loadings))[-5:][::-1]
            top_elements = [unique_elements[idx] for idx in top_indices]
            top_loadings = [pc_loadings[idx] for idx in top_indices]
            
            print(f"PC{i+1} (variance: {pca.explained_variance_ratio_[i]:.3f}, "
                  f"perf. corr: {pc_performance_correlations[i]:>6.3f}):")
            for elem, loading in zip(top_elements, top_loadings):
                print(f"  {elem}: {loading:>8.4f}")
            print()
        
        return {
            'pca_element_scores': pca_element_scores,
            'pca_model': pca,
            'loadings': loadings,
            'explained_variance_ratio': pca.explained_variance_ratio_,
            'pc_performance_correlations': pc_performance_correlations,
            'n_components_95': n_components_95,
            'element_names': unique_elements
        }

    def get_score(self):
        theo_data_df = pd.read_csv(self.config.theo_8M_fp)
        theo_data_df['rate_limiting_barrier'] = theo_data_df['rate_limiting_barrier'].map(lambda x: np.exp(-x))
        elements_list = []
        performance_list = []
        unique_elements = set()
        for _, row in theo_data_df.iterrows():
            elements = re.findall(r'[A-Z][a-z]*', row['reduced_slab'])
            unique_elements.update(elements)
            elements_list.append(elements)
            performance_list.append(row['rate_limiting_barrier'])
        unique_elements = list(unique_elements)
        
        # Get comprehensive analysis results
        results = self.get_score_by_random_forest_and_shap(elements_list, performance_list, unique_elements)
        
        # Get PCA + Loading Analysis results for comparison
        pca_results = self.get_score_by_pca_loading_analysis(elements_list, performance_list, unique_elements)
        
        # Display Random Forest SHAP scores
        print("=== Random Forest SHAP Element Scores ===")
        print("(Negative values indicate better performance contribution)")
        print("-" * 70)
        rf_scores = results['rf_shap_scores']
        for element, score in sorted(rf_scores.items(), key=lambda x: x[1]):
            print(f"{element:>2}: {score:>8.4f}")
        print()
        
        # Display Linear Regression coefficients
        print("=== Linear Regression Baseline Coefficients ===")
        print("(Negative values indicate better performance contribution)")
        print("-" * 70)
        lr_scores = results['lr_coefficients']
        for element, coef in sorted(lr_scores.items(), key=lambda x: x[1]):
            print(f"{element:>2}: {coef:>8.4f}")
        print()
        
        # Display PCA Loading Analysis scores
        print("=== PCA Loading Analysis Element Scores ===")
        print("(Negative values indicate better performance contribution)")
        print("-" * 70)
        pca_scores = pca_results['pca_element_scores']
        for element, score in sorted(pca_scores.items(), key=lambda x: x[1]):
            print(f"{element:>2}: {score:>8.4f}")
        print()
        
        # Display model comparison
        print("=== Model Performance Comparison ===")
        print(f"Random Forest R² Score: {results['rf_r2_score']:.4f}")
        print(f"Linear Regression R² Score: {results['lr_r2_score']:.4f}")
        print(f"PCA Analysis - Components for 95% variance: {pca_results['n_components_95']}")
        print()
        
        # Add synergistic effects analysis
        synergistic_results = self.analyze_synergistic_effects(elements_list, performance_list, unique_elements)
        
        # Combine all results
        comprehensive_results = {
            **results,
            'pca_analysis': pca_results,
            'synergistic_effects': synergistic_results
        }
        
        return comprehensive_results


if __name__ == '__main__':
    config = ConfigUtils.load_config('../config_v2.json').her_config
    elements_analysis = ElementsAnalysis(config)
    elements_analysis.get_score()
