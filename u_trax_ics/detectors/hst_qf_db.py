"""
HST-QF-DB: Half-Space Trees with Quantile Filtering and Drift-aware Branching
Modified HST with per-feature drift awareness and phase normalization.
"""

import numpy as np
from typing import List, Optional
from collections import deque


class HSTNode:
    """Node in a Half-Space Tree."""
    
    def __init__(self, depth: int, n_samples: int = 0):
        self.depth = depth
        self.n_samples = n_samples
        self.left: Optional['HSTNode'] = None
        self.right: Optional['HSTNode'] = None
        self.split_feature: Optional[int] = None
        self.split_value: Optional[float] = None
        self.is_leaf = True


class HalfSpaceTree:
    """
    Half-Space Tree for streaming anomaly detection.
    """
    
    def __init__(self, max_depth: int, n_features: int, drift_alpha: float = 0.01):
        self.max_depth = max_depth
        self.n_features = n_features
        self.drift_alpha = drift_alpha
        self.root: Optional[HSTNode] = None
        
        # Drift tracking per feature
        self.feature_means = np.zeros(n_features)
        self.feature_vars = np.ones(n_features)
        self.n_samples = 0
        
    def update_drift_stats(self, x: np.ndarray):
        """Update per-feature drift statistics."""
        if self.n_samples == 0:
            self.feature_means = x.copy()
            self.feature_vars = np.ones_like(x)
        else:
            delta = x - self.feature_means
            self.feature_means += self.drift_alpha * delta
            self.feature_vars = (1 - self.drift_alpha) * self.feature_vars + \
                               self.drift_alpha * (delta ** 2)
        self.n_samples += 1
    
    def insert(self, x: np.ndarray) -> float:
        """
        Insert a sample and return anomaly score.
        
        Args:
            x: Input sample
            
        Returns:
            Anomaly score (depth-based)
        """
        self.update_drift_stats(x)
        
        if self.root is None:
            self.root = HSTNode(depth=0, n_samples=1)
            return 0.0
        
        # Traverse tree and get depth
        depth = self._traverse_and_update(self.root, x, 0)
        
        # Anomaly score: normalized depth (lower depth = more anomalous)
        max_possible_depth = self.max_depth
        score = 1.0 - (depth / max_possible_depth)
        
        return score
    
    def _traverse_and_update(self, node: HSTNode, x: np.ndarray, depth: int) -> int:
        """Traverse tree, update counts, and return depth."""
        node.n_samples += 1
        
        if node.is_leaf or depth >= self.max_depth:
            # Split if needed
            if node.n_samples > 1 and depth < self.max_depth:
                self._split_node(node, x)
            return depth
        
        # Navigate based on split
        if x[node.split_feature] <= node.split_value:
            if node.left is None:
                node.left = HSTNode(depth=depth + 1, n_samples=1)
                return depth + 1
            return self._traverse_and_update(node.left, x, depth + 1)
        else:
            if node.right is None:
                node.right = HSTNode(depth=depth + 1, n_samples=1)
                return depth + 1
            return self._traverse_and_update(node.right, x, depth + 1)
    
    def _split_node(self, node: HSTNode, x: np.ndarray):
        """Split a leaf node using drift-weighted feature selection."""
        # Select feature weighted by drift (higher variance = more likely)
        drift_weights = self.feature_vars / (np.sum(self.feature_vars) + 1e-8)
        node.split_feature = np.random.choice(self.n_features, p=drift_weights)
        
        # Split at current feature value
        node.split_value = x[node.split_feature]
        node.is_leaf = False


class HSTQFDBDetector:
    """
    HST-QF-DB: Ensemble of Half-Space Trees with Quantile Filtering
    and Drift-aware Branching.
    """
    
    def __init__(self, n_trees: int = 25, max_depth: int = 15, 
                 window_size: int = 256, quantile_threshold: float = 0.95,
                 drift_alpha: float = 0.01, phase_aware: bool = True):
        """
        Initialize HST-QF-DB detector.
        
        Args:
            n_trees: Number of trees in ensemble
            max_depth: Maximum tree depth
            window_size: Window size for quantile calculation
            quantile_threshold: Quantile threshold for anomaly detection
            drift_alpha: Learning rate for drift statistics
            phase_aware: Whether to maintain per-phase models
        """
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.window_size = window_size
        self.quantile_threshold = quantile_threshold
        self.drift_alpha = drift_alpha
        self.phase_aware = phase_aware
        
        self.trees: List[HalfSpaceTree] = []
        self.n_features: Optional[int] = None
        
        # Score history for quantile calculation
        self.score_window = deque(maxlen=window_size)
        
        # Phase-specific models
        self.phase_models = {}
        self.current_phase = 0
        
    def _get_trees(self, phase: int) -> List[HalfSpaceTree]:
        """Get trees for current phase."""
        if not self.phase_aware:
            return self.trees
        
        if phase not in self.phase_models:
            self.phase_models[phase] = [
                HalfSpaceTree(self.max_depth, self.n_features, self.drift_alpha)
                for _ in range(self.n_trees)
            ]
        return self.phase_models[phase]
    
    def fit(self, X: np.ndarray, phase: int = 0):
        """
        Initialize detector with batch data.
        
        Args:
            X: Training data (n_samples, n_features)
            phase: Current phase ID
        """
        self.n_features = X.shape[1]
        self.current_phase = phase
        
        # Initialize trees
        trees = self._get_trees(phase)
        if not trees:
            trees = [
                HalfSpaceTree(self.max_depth, self.n_features, self.drift_alpha)
                for _ in range(self.n_trees)
            ]
            if self.phase_aware:
                self.phase_models[phase] = trees
            else:
                self.trees = trees
        
        # Warm up with training data
        for x in X:
            self.score(x, phase)
    
    def score(self, x: np.ndarray, phase: int = 0) -> float:
        """
        Compute anomaly score for a sample.
        
        Args:
            x: Input sample (n_features,)
            phase: Current phase ID
            
        Returns:
            Anomaly score (0 = normal, 1 = anomalous)
        """
        if self.n_features is None:
            self.n_features = len(x)
        
        self.current_phase = phase
        trees = self._get_trees(phase)
        
        # Get scores from all trees
        tree_scores = []
        for tree in trees:
            score = tree.insert(x)
            tree_scores.append(score)
        
        # Average score
        avg_score = np.mean(tree_scores)
        
        # Update score window
        self.score_window.append(avg_score)
        
        # Quantile-based normalization
        if len(self.score_window) >= 10:
            threshold = np.quantile(list(self.score_window), self.quantile_threshold)
            normalized_score = min(avg_score / (threshold + 1e-8), 1.0)
        else:
            normalized_score = avg_score
        
        return normalized_score
    
    def get_feature_importance(self) -> np.ndarray:
        """
        Get feature importance based on drift statistics.
        
        Returns:
            Feature importance scores
        """
        trees = self._get_trees(self.current_phase)
        if not trees:
            return np.zeros(self.n_features)
        
        # Aggregate drift statistics across trees
        importance = np.zeros(self.n_features)
        for tree in trees:
            importance += tree.feature_vars
        
        importance /= len(trees)
        importance /= (np.sum(importance) + 1e-8)
        
        return importance
