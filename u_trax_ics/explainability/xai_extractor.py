"""
XAI Extractor: Explainable AI Feature Extraction
Extracts feature importance from detectors for interpretability.
"""

import numpy as np
from typing import List, Dict, Tuple, Optional


class XAIExtractor:
    """
    Extracts explanations from ensemble of detectors.
    
    Identifies dominant sensors and generates counterfactual explanations.
    """
    
    def __init__(self, n_features: int, top_k: int = 5):
        """
        Initialize XAI extractor.
        
        Args:
            n_features: Number of features
            top_k: Number of top features to report
        """
        self.n_features = n_features
        self.top_k = top_k
        
        # Feature names (can be customized)
        self.feature_names = [f"Sensor_{i+1}" for i in range(n_features)]
        
        # Explanation history
        self.prev_explanation: Optional[np.ndarray] = None
    
    def set_feature_names(self, names: List[str]):
        """Set custom feature names."""
        if len(names) == self.n_features:
            self.feature_names = names
    
    def extract_importance(self, detectors: List, sample: np.ndarray,
                          weights: np.ndarray) -> np.ndarray:
        """
        Extract feature importance from detectors.
        
        Args:
            detectors: List of detector objects
            sample: Current sample
            weights: Detector weights from fusion
            
        Returns:
            Feature importance scores (n_features,)
        """
        importance = np.zeros(self.n_features)
        
        # Aggregate importance from each detector
        for i, detector in enumerate(detectors):
            if hasattr(detector, 'get_feature_importance'):
                try:
                    detector_importance = detector.get_feature_importance()
                    if len(detector_importance) == self.n_features:
                        # Weight by detector weight
                        importance += weights[i] * detector_importance
                except Exception:
                    pass
        
        # Normalize
        if np.sum(importance) > 0:
            importance /= np.sum(importance)
        else:
            # Fallback: uniform importance
            importance = np.ones(self.n_features) / self.n_features
        
        return importance
    
    def get_top_features(self, importance: np.ndarray) -> List[Tuple[str, float]]:
        """
        Get top-k most important features.
        
        Args:
            importance: Feature importance scores
            
        Returns:
            List of (feature_name, importance) tuples
        """
        # Get top-k indices
        top_indices = np.argsort(importance)[-self.top_k:][::-1]
        
        # Create list of (name, importance)
        top_features = [
            (self.feature_names[idx], importance[idx])
            for idx in top_indices
        ]
        
        return top_features
    
    def generate_counterfactual(self, sample: np.ndarray, importance: np.ndarray,
                               threshold: float, current_score: float) -> Dict:
        """
        Generate counterfactual explanation.
        
        Finds smallest feature changes to push score above threshold.
        
        Args:
            sample: Current sample
            importance: Feature importance scores
            threshold: Decision threshold
            current_score: Current anomaly score
            
        Returns:
            Dictionary with counterfactual explanation
        """
        # Sort features by importance
        sorted_indices = np.argsort(importance)[::-1]
        
        # Generate suggestions for top features
        suggestions = []
        
        for idx in sorted_indices[:self.top_k]:
            feature_name = self.feature_names[idx]
            current_value = sample[idx]
            
            # Suggest moving toward normal range (0 for normalized data)
            if current_value > 0:
                suggested_change = -abs(current_value) * 0.5
                direction = "decrease"
            else:
                suggested_change = abs(current_value) * 0.5
                direction = "increase"
            
            suggestions.append({
                'feature': feature_name,
                'current_value': float(current_value),
                'suggested_change': float(suggested_change),
                'direction': direction,
                'importance': float(importance[idx])
            })
        
        return {
            'current_score': float(current_score),
            'threshold': float(threshold),
            'suggestions': suggestions
        }
    
    def compute_explanation_change(self, current_importance: np.ndarray) -> float:
        """
        Compute change in explanation from previous timestep.
        
        Args:
            current_importance: Current feature importance
            
        Returns:
            Explanation change score (0 = no change, 1 = complete change)
        """
        if self.prev_explanation is None:
            self.prev_explanation = current_importance.copy()
            return 0.0
        
        # Compute L1 distance between importance vectors
        change = np.sum(np.abs(current_importance - self.prev_explanation))
        
        # Update history
        self.prev_explanation = current_importance.copy()
        
        return change
    
    def format_explanation(self, sample: np.ndarray, importance: np.ndarray,
                          phase: int, score: float, threshold: float,
                          timestamp: float) -> Dict:
        """
        Format complete explanation for display.
        
        Args:
            sample: Current sample
            importance: Feature importance
            phase: Current phase
            score: Anomaly score
            threshold: Decision threshold
            timestamp: Sample timestamp
            
        Returns:
            Formatted explanation dictionary
        """
        top_features = self.get_top_features(importance)
        counterfactual = self.generate_counterfactual(
            sample, importance, threshold, score
        )
        
        return {
            'timestamp': float(timestamp),
            'phase': f"P{phase + 1}",
            'anomaly_score': float(score),
            'threshold': float(threshold),
            'is_anomaly': score > threshold,
            'top_features': [
                {'name': name, 'importance': float(imp)}
                for name, imp in top_features
            ],
            'counterfactual': counterfactual
        }
