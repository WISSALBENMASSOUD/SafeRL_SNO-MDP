"""
FOAF-U: Fully-Online Adaptive Fusion (Unsupervised)
Multi-arm bandit fusion of detector p-values with drift and XAI penalties.
"""

import numpy as np
from typing import List, Dict, Optional


class FOAFUFusion:
    """
    Adaptive fusion of multiple detectors using multi-arm bandit (Hedge/Exp3).
    
    Updates detector weights based on performance feedback including:
    - False negatives (high penalty)
    - False positives (medium penalty)
    - Latency (low penalty)
    - Explanation stability (low penalty)
    """
    
    def __init__(self, n_detectors: int = 4, learning_rate: float = 0.1,
                 fn_weight: float = 3.0, fp_weight: float = 1.0,
                 latency_weight: float = 0.1, explain_weight: float = 0.1,
                 phase_aware: bool = True):
        """
        Initialize FOAF-U fusion.
        
        Args:
            n_detectors: Number of detectors to fuse
            learning_rate: Learning rate for weight updates
            fn_weight: Weight for false negative penalty
            fp_weight: Weight for false positive penalty
            latency_weight: Weight for latency penalty
            explain_weight: Weight for explanation change penalty
            phase_aware: Whether to maintain per-phase weights
        """
        self.n_detectors = n_detectors
        self.learning_rate = learning_rate
        self.fn_weight = fn_weight
        self.fp_weight = fp_weight
        self.latency_weight = latency_weight
        self.explain_weight = explain_weight
        self.phase_aware = phase_aware
        
        # Detector weights (uniform initialization)
        self.weights = np.ones(n_detectors) / n_detectors
        
        # Phase-specific weights
        self.phase_weights = {}
        self.current_phase = 0
        
        # Performance tracking
        self.cumulative_rewards = np.zeros(n_detectors)
        self.n_updates = 0
        
        # Previous explanation for stability
        self.prev_explanation: Optional[np.ndarray] = None
    
    def _get_weights(self, phase: int) -> np.ndarray:
        """Get weights for current phase."""
        if not self.phase_aware:
            return self.weights
        
        if phase not in self.phase_weights:
            self.phase_weights[phase] = np.ones(self.n_detectors) / self.n_detectors
        
        return self.phase_weights[phase]
    
    def fuse(self, p_values: np.ndarray, phase: int = 0) -> float:
        """
        Fuse detector p-values into single risk score.
        
        Args:
            p_values: Array of p-values from detectors (n_detectors,)
            phase: Current phase ID
            
        Returns:
            Fused risk score (p-value)
        """
        self.current_phase = phase
        weights = self._get_weights(phase)
        
        # Weighted average of p-values
        fused_p_value = np.dot(weights, p_values)
        
        return np.clip(fused_p_value, 0.0, 1.0)
    
    def update(self, p_values: np.ndarray, prediction: int, label: Optional[int],
               latencies: Optional[np.ndarray] = None,
               explanation_change: float = 0.0, phase: int = 0):
        """
        Update detector weights based on feedback.
        
        Args:
            p_values: Array of p-values from detectors
            prediction: Predicted label (0 = normal, 1 = anomaly)
            label: True label (if available, for supervised feedback)
            latencies: Detector latencies in ms (optional)
            explanation_change: Change in explanation (optional)
            phase: Current phase ID
        """
        self.current_phase = phase
        weights = self._get_weights(phase)
        
        # Compute loss for each detector
        losses = np.zeros(self.n_detectors)
        
        if label is not None:
            # Supervised feedback available
            for i in range(self.n_detectors):
                # Convert p-value to prediction (low p-value = anomaly)
                detector_pred = 1 if p_values[i] < 0.5 else 0
                
                # False negative penalty
                if label == 1 and detector_pred == 0:
                    losses[i] += self.fn_weight
                
                # False positive penalty
                if label == 0 and detector_pred == 1:
                    losses[i] += self.fp_weight
        else:
            # Unsupervised: use ensemble disagreement as proxy
            fused_pred = prediction
            
            for i in range(self.n_detectors):
                detector_pred = 1 if p_values[i] < 0.5 else 0
                
                # Penalize disagreement with ensemble
                if detector_pred != fused_pred:
                    losses[i] += 0.5
        
        # Latency penalty
        if latencies is not None:
            max_latency = np.max(latencies) + 1e-8
            normalized_latencies = latencies / max_latency
            losses += self.latency_weight * normalized_latencies
        
        # Explanation stability penalty
        losses += self.explain_weight * explanation_change
        
        # Convert losses to rewards
        rewards = 1.0 - losses / (np.max(losses) + 1e-8)
        
        # Update cumulative rewards
        self.cumulative_rewards += rewards
        
        # Hedge/Exp3 weight update
        weights *= np.exp(self.learning_rate * rewards)
        weights /= np.sum(weights)  # Normalize
        
        # Update weights
        if self.phase_aware:
            self.phase_weights[phase] = weights
        else:
            self.weights = weights
        
        self.n_updates += 1
    
    def get_weights(self, phase: int = 0) -> np.ndarray:
        """
        Get current detector weights.
        
        Args:
            phase: Current phase ID
            
        Returns:
            Array of weights
        """
        return self._get_weights(phase).copy()
    
    def get_statistics(self, phase: int = 0) -> Dict:
        """
        Get fusion statistics.
        
        Args:
            phase: Current phase ID
            
        Returns:
            Dictionary of statistics
        """
        weights = self._get_weights(phase)
        
        return {
            'weights': weights.tolist(),
            'entropy': -np.sum(weights * np.log(weights + 1e-8)),
            'max_weight': np.max(weights),
            'min_weight': np.min(weights),
            'n_updates': self.n_updates,
            'cumulative_rewards': self.cumulative_rewards.tolist()
        }
