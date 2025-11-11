"""
iForest-ASD++: Isolation Forest with Adaptive Subsampling and Shadow Forest
Modified iForest with continuity through drifts via shadow forest mechanism.
"""

import numpy as np
from typing import List, Optional, Tuple
from collections import deque


class IsolationTree:
    """Single isolation tree."""
    
    def __init__(self, max_depth: int):
        self.max_depth = max_depth
        self.split_feature: Optional[int] = None
        self.split_value: Optional[float] = None
        self.left: Optional['IsolationTree'] = None
        self.right: Optional['IsolationTree'] = None
        self.size = 0
        self.depth = 0
    
    def fit(self, X: np.ndarray, depth: int = 0):
        """Build tree recursively."""
        self.depth = depth
        self.size = len(X)
        
        if depth >= self.max_depth or len(X) <= 1:
            return
        
        # Random feature and split
        n_features = X.shape[1]
        self.split_feature = np.random.randint(0, n_features)
        
        feature_values = X[:, self.split_feature]
        min_val, max_val = feature_values.min(), feature_values.max()
        
        if min_val == max_val:
            return
        
        self.split_value = np.random.uniform(min_val, max_val)
        
        # Split data
        left_mask = feature_values <= self.split_value
        right_mask = ~left_mask
        
        if np.any(left_mask):
            self.left = IsolationTree(self.max_depth)
            self.left.fit(X[left_mask], depth + 1)
        
        if np.any(right_mask):
            self.right = IsolationTree(self.max_depth)
            self.right.fit(X[right_mask], depth + 1)
    
    def path_length(self, x: np.ndarray) -> float:
        """Get path length for a sample."""
        if self.split_feature is None:
            # Leaf node: adjust for tree size
            return self.depth + self._c(self.size)
        
        if x[self.split_feature] <= self.split_value:
            if self.left is not None:
                return self.left.path_length(x)
        else:
            if self.right is not None:
                return self.right.path_length(x)
        
        return self.depth + self._c(self.size)
    
    @staticmethod
    def _c(n: int) -> float:
        """Average path length of unsuccessful search in BST."""
        if n <= 1:
            return 0
        return 2.0 * (np.log(n - 1) + 0.5772156649) - 2.0 * (n - 1) / n


class IForestASDPPDetector:
    """
    iForest-ASD++: Isolation Forest with Adaptive Subsampling and Shadow Forest.
    
    Maintains continuity through drifts using a shadow forest that gradually
    replaces the main forest.
    """
    
    def __init__(self, n_trees: int = 100, subsample_size: int = 256,
                 shadow_ratio: float = 0.5, adaptation_rate: float = 0.01,
                 phase_aware: bool = True):
        """
        Initialize iForest-ASD++ detector.
        
        Args:
            n_trees: Number of trees in main forest
            subsample_size: Subsample size for each tree
            shadow_ratio: Ratio of shadow forest size to main forest
            adaptation_rate: Rate of forest replacement
            phase_aware: Whether to maintain per-phase models
        """
        self.n_trees = n_trees
        self.subsample_size = subsample_size
        self.shadow_ratio = shadow_ratio
        self.adaptation_rate = adaptation_rate
        self.phase_aware = phase_aware
        
        self.n_shadow_trees = int(n_trees * shadow_ratio)
        
        # Main and shadow forests
        self.main_forest: List[IsolationTree] = []
        self.shadow_forest: List[IsolationTree] = []
        
        # Adaptive buffer for retraining
        self.buffer = deque(maxlen=subsample_size * 2)
        self.n_samples_since_update = 0
        self.update_interval = subsample_size
        
        # Phase-specific models
        self.phase_models = {}
        self.current_phase = 0
        
        self.n_features: Optional[int] = None
        self.max_depth = int(np.ceil(np.log2(subsample_size)))
    
    def _get_forests(self, phase: int) -> Tuple[List[IsolationTree], List[IsolationTree]]:
        """Get forests for current phase."""
        if not self.phase_aware:
            return self.main_forest, self.shadow_forest
        
        if phase not in self.phase_models:
            self.phase_models[phase] = {
                'main': [],
                'shadow': []
            }
        
        return (
            self.phase_models[phase]['main'],
            self.phase_models[phase]['shadow']
        )
    
    def fit(self, X: np.ndarray, phase: int = 0):
        """
        Initialize detector with batch data.
        
        Args:
            X: Training data (n_samples, n_features)
            phase: Current phase ID
        """
        self.n_features = X.shape[1]
        self.current_phase = phase
        
        # Build main forest
        main_forest, _ = self._get_forests(phase)
        main_forest.clear()
        
        for _ in range(self.n_trees):
            # Subsample
            if len(X) > self.subsample_size:
                indices = np.random.choice(len(X), self.subsample_size, replace=False)
                X_sub = X[indices]
            else:
                X_sub = X
            
            # Build tree
            tree = IsolationTree(self.max_depth)
            tree.fit(X_sub)
            main_forest.append(tree)
        
        if self.phase_aware:
            self.phase_models[phase]['main'] = main_forest
        else:
            self.main_forest = main_forest
        
        # Initialize buffer
        for x in X[-self.subsample_size:]:
            self.buffer.append(x)
    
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
        main_forest, shadow_forest = self._get_forests(phase)
        
        # Add to buffer
        self.buffer.append(x.copy())
        self.n_samples_since_update += 1
        
        # Adaptive forest update
        if self.n_samples_since_update >= self.update_interval:
            self._update_shadow_forest(phase)
            self.n_samples_since_update = 0
        
        # Compute path lengths from main forest
        if not main_forest:
            return 0.0
        
        path_lengths = []
        for tree in main_forest:
            path_lengths.append(tree.path_length(x))
        
        # Include shadow forest if available
        if shadow_forest:
            for tree in shadow_forest:
                path_lengths.append(tree.path_length(x))
        
        # Average path length
        avg_path_length = np.mean(path_lengths)
        
        # Normalize to anomaly score
        c = IsolationTree._c(self.subsample_size)
        score = 2 ** (-avg_path_length / c)
        
        return score
    
    def _update_shadow_forest(self, phase: int):
        """Update shadow forest and gradually replace main forest."""
        if len(self.buffer) < self.subsample_size:
            return
        
        main_forest, shadow_forest = self._get_forests(phase)
        
        # Build new shadow trees
        X_buffer = np.array(list(self.buffer))
        new_shadow_trees = []
        
        for _ in range(self.n_shadow_trees):
            indices = np.random.choice(len(X_buffer), 
                                      min(self.subsample_size, len(X_buffer)),
                                      replace=False)
            X_sub = X_buffer[indices]
            
            tree = IsolationTree(self.max_depth)
            tree.fit(X_sub)
            new_shadow_trees.append(tree)
        
        # Replace oldest trees in main forest with shadow trees
        n_replace = max(1, int(len(main_forest) * self.adaptation_rate))
        
        if len(main_forest) >= n_replace:
            # Remove oldest trees
            main_forest[:n_replace] = []
        
        # Add shadow trees to main forest
        if shadow_forest:
            main_forest.extend(shadow_forest[:n_replace])
        
        # Update shadow forest
        shadow_forest.clear()
        shadow_forest.extend(new_shadow_trees)
        
        # Update phase models
        if self.phase_aware:
            self.phase_models[phase]['main'] = main_forest
            self.phase_models[phase]['shadow'] = shadow_forest
        else:
            self.main_forest = main_forest
            self.shadow_forest = shadow_forest
    
    def get_feature_importance(self) -> np.ndarray:
        """
        Get feature importance based on split frequency.
        
        Returns:
            Feature importance scores
        """
        if self.n_features is None:
            return np.array([])
        
        main_forest, shadow_forest = self._get_forests(self.current_phase)
        all_trees = main_forest + shadow_forest
        
        if not all_trees:
            return np.zeros(self.n_features)
        
        importance = np.zeros(self.n_features)
        
        def count_splits(tree: IsolationTree):
            if tree.split_feature is not None:
                importance[tree.split_feature] += 1
                if tree.left:
                    count_splits(tree.left)
                if tree.right:
                    count_splits(tree.right)
        
        for tree in all_trees:
            count_splits(tree)
        
        importance /= (np.sum(importance) + 1e-8)
        return importance
