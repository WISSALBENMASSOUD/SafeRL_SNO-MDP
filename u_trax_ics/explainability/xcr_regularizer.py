"""
XCR Regularizer: Explanation Consistency Regularizer
Penalizes rapid changes in explanations to maintain stability.
"""

import numpy as np
from typing import List, Optional
from collections import deque


class XCRRegularizer:
    """
    Regularizes explanations for temporal consistency.
    
    Penalizes rapid changes in top-k features to keep explanations stable
    and interpretable over time.
    """
    
    def __init__(self, top_k: int = 5, window_size: int = 10,
                 stability_weight: float = 0.2):
        """
        Initialize XCR regularizer.
        
        Args:
            top_k: Number of top features to track
            window_size: Window size for stability computation
            stability_weight: Weight for stability penalty
        """
        self.top_k = top_k
        self.window_size = window_size
        self.stability_weight = stability_weight
        
        # History of top features
        self.feature_history: deque = deque(maxlen=window_size)
        
        # Smoothed importance
        self.smoothed_importance: Optional[np.ndarray] = None
        self.alpha = 0.3  # Smoothing factor
    
    def regularize(self, importance: np.ndarray) -> np.ndarray:
        """
        Apply temporal smoothing to feature importance.
        
        Args:
            importance: Raw feature importance scores
            
        Returns:
            Smoothed importance scores
        """
        if self.smoothed_importance is None:
            self.smoothed_importance = importance.copy()
        else:
            # Exponential moving average
            self.smoothed_importance = (
                self.alpha * importance +
                (1 - self.alpha) * self.smoothed_importance
            )
        
        return self.smoothed_importance.copy()
    
    def compute_stability_penalty(self, importance: np.ndarray) -> float:
        """
        Compute penalty for explanation instability.
        
        Args:
            importance: Current feature importance
            
        Returns:
            Stability penalty (0 = stable, 1 = unstable)
        """
        # Get current top-k features
        top_k_indices = set(np.argsort(importance)[-self.top_k:])
        
        # Add to history
        self.feature_history.append(top_k_indices)
        
        if len(self.feature_history) < 2:
            return 0.0
        
        # Compute Jaccard distance between consecutive top-k sets
        prev_top_k = self.feature_history[-2]
        
        intersection = len(top_k_indices & prev_top_k)
        union = len(top_k_indices | prev_top_k)
        
        if union == 0:
            jaccard_similarity = 1.0
        else:
            jaccard_similarity = intersection / union
        
        # Penalty is inverse of similarity
        penalty = 1.0 - jaccard_similarity
        
        return penalty * self.stability_weight
    
    def get_stable_top_features(self, importance: np.ndarray,
                               feature_names: List[str]) -> List[str]:
        """
        Get most stable top features over recent history.
        
        Args:
            importance: Current feature importance
            feature_names: List of feature names
            
        Returns:
            List of stable top feature names
        """
        if len(self.feature_history) == 0:
            # No history: return current top-k
            top_indices = np.argsort(importance)[-self.top_k:][::-1]
            return [feature_names[i] for i in top_indices]
        
        # Count frequency of each feature in top-k over history
        feature_counts = {}
        for top_k_set in self.feature_history:
            for idx in top_k_set:
                feature_counts[idx] = feature_counts.get(idx, 0) + 1
        
        # Sort by frequency
        sorted_features = sorted(feature_counts.items(),
                               key=lambda x: x[1], reverse=True)
        
        # Return top-k most frequent
        stable_indices = [idx for idx, _ in sorted_features[:self.top_k]]
        return [feature_names[i] for i in stable_indices]
    
    def get_statistics(self) -> dict:
        """Get regularizer statistics."""
        if len(self.feature_history) < 2:
            stability = 1.0
        else:
            # Compute average stability over window
            stabilities = []
            for i in range(1, len(self.feature_history)):
                prev_set = self.feature_history[i-1]
                curr_set = self.feature_history[i]
                
                intersection = len(prev_set & curr_set)
                union = len(prev_set | curr_set)
                
                if union > 0:
                    stabilities.append(intersection / union)
            
            stability = np.mean(stabilities) if stabilities else 1.0
        
        return {
            'stability': float(stability),
            'window_size': len(self.feature_history),
            'smoothing_alpha': self.alpha
        }
