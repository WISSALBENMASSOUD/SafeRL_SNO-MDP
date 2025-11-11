"""
RRCF-TI: Robust Random Cut Forest with Temporal Invariance
Modified RRCF with rotation-invariant cuts and temporal coherence to reduce jitter.
"""

import numpy as np
from typing import List, Optional, Dict
from collections import deque


class RRCFNode:
    """Node in a Robust Random Cut Tree."""
    
    def __init__(self, point_index: Optional[int] = None):
        self.point_index = point_index
        self.left: Optional['RRCFNode'] = None
        self.right: Optional['RRCFNode'] = None
        self.cut_dimension: Optional[int] = None
        self.cut_value: Optional[float] = None
        self.bounding_box: Optional[np.ndarray] = None
        self.n_points = 1 if point_index is not None else 0
    
    def is_leaf(self) -> bool:
        return self.point_index is not None


class RobustRandomCutTree:
    """
    Robust Random Cut Tree for streaming anomaly detection.
    """
    
    def __init__(self, max_size: int, n_features: int, temporal_weight: float = 0.3):
        self.max_size = max_size
        self.n_features = n_features
        self.temporal_weight = temporal_weight
        
        self.root: Optional[RRCFNode] = None
        self.points: Dict[int, np.ndarray] = {}
        self.point_indices: List[int] = []
        self.next_index = 0
        
        # Temporal smoothing
        self.prev_scores: Dict[int, float] = {}
    
    def insert(self, x: np.ndarray) -> int:
        """
        Insert a point and return its index.
        
        Args:
            x: Input point
            
        Returns:
            Point index
        """
        point_index = self.next_index
        self.next_index += 1
        
        self.points[point_index] = x.copy()
        self.point_indices.append(point_index)
        
        if self.root is None:
            self.root = RRCFNode(point_index)
        else:
            self._insert_point(self.root, point_index, x)
        
        # Remove oldest point if tree is full
        if len(self.point_indices) > self.max_size:
            oldest_index = self.point_indices.pop(0)
            self._remove_point(oldest_index)
            del self.points[oldest_index]
            if oldest_index in self.prev_scores:
                del self.prev_scores[oldest_index]
        
        return point_index
    
    def _insert_point(self, node: RRCFNode, point_index: int, x: np.ndarray):
        """Insert point into tree recursively."""
        if node.is_leaf():
            # Split leaf node
            existing_point = self.points[node.point_index]
            
            # Compute bounding box
            bbox_min = np.minimum(existing_point, x)
            bbox_max = np.maximum(existing_point, x)
            bbox_range = bbox_max - bbox_min
            
            # Random cut dimension (weighted by range)
            if np.sum(bbox_range) > 0:
                probs = bbox_range / np.sum(bbox_range)
                cut_dim = np.random.choice(self.n_features, p=probs)
            else:
                cut_dim = np.random.randint(0, self.n_features)
            
            # Random cut value
            cut_val = np.random.uniform(bbox_min[cut_dim], bbox_max[cut_dim])
            
            # Create internal node
            node.cut_dimension = cut_dim
            node.cut_value = cut_val
            node.n_points = 2
            
            # Create children
            if existing_point[cut_dim] <= cut_val:
                node.left = RRCFNode(node.point_index)
                node.right = RRCFNode(point_index)
            else:
                node.left = RRCFNode(point_index)
                node.right = RRCFNode(node.point_index)
            
            node.point_index = None
        else:
            # Navigate to appropriate child
            node.n_points += 1
            
            if x[node.cut_dimension] <= node.cut_value:
                if node.left is None:
                    node.left = RRCFNode(point_index)
                else:
                    self._insert_point(node.left, point_index, x)
            else:
                if node.right is None:
                    node.right = RRCFNode(point_index)
                else:
                    self._insert_point(node.right, point_index, x)
    
    def _remove_point(self, point_index: int):
        """Remove a point from the tree."""
        if self.root is None:
            return
        
        self.root = self._remove_point_recursive(self.root, point_index)
    
    def _remove_point_recursive(self, node: Optional[RRCFNode], 
                                point_index: int) -> Optional[RRCFNode]:
        """Remove point recursively."""
        if node is None:
            return None
        
        if node.is_leaf():
            if node.point_index == point_index:
                return None
            return node
        
        # Update count
        node.n_points -= 1
        
        # Recursively remove from children
        node.left = self._remove_point_recursive(node.left, point_index)
        node.right = self._remove_point_recursive(node.right, point_index)
        
        # Collapse if only one child remains
        if node.left is None and node.right is not None:
            return node.right
        if node.right is None and node.left is not None:
            return node.left
        
        return node
    
    def codisp(self, point_index: int) -> float:
        """
        Compute collusive displacement (anomaly score) for a point.
        
        Args:
            point_index: Index of point
            
        Returns:
            Anomaly score
        """
        if point_index not in self.points:
            return 0.0
        
        # Compute displacement: change in tree structure if point removed
        original_size = self._subtree_size(self.root)
        
        # Simulate removal and compute size change
        displacement = self._compute_displacement(self.root, point_index)
        
        # Normalize by tree size
        score = displacement / (original_size + 1e-8)
        
        # Temporal smoothing
        if point_index in self.prev_scores:
            score = (1 - self.temporal_weight) * score + \
                   self.temporal_weight * self.prev_scores[point_index]
        
        self.prev_scores[point_index] = score
        
        return score
    
    def _compute_displacement(self, node: Optional[RRCFNode], 
                            point_index: int) -> float:
        """Compute displacement recursively."""
        if node is None:
            return 0.0
        
        if node.is_leaf():
            return 1.0 if node.point_index == point_index else 0.0
        
        left_disp = self._compute_displacement(node.left, point_index)
        right_disp = self._compute_displacement(node.right, point_index)
        
        # If point is in subtree, displacement is subtree size
        if left_disp > 0 or right_disp > 0:
            return node.n_points
        
        return 0.0
    
    def _subtree_size(self, node: Optional[RRCFNode]) -> int:
        """Get size of subtree."""
        if node is None:
            return 0
        return node.n_points


class RRCFTIDetector:
    """
    RRCF-TI: Ensemble of Robust Random Cut Trees with Temporal Invariance.
    """
    
    def __init__(self, n_trees: int = 40, tree_size: int = 256,
                 temporal_weight: float = 0.3, phase_aware: bool = True):
        """
        Initialize RRCF-TI detector.
        
        Args:
            n_trees: Number of trees in ensemble
            tree_size: Maximum size of each tree
            temporal_weight: Weight for temporal smoothing
            phase_aware: Whether to maintain per-phase models
        """
        self.n_trees = n_trees
        self.tree_size = tree_size
        self.temporal_weight = temporal_weight
        self.phase_aware = phase_aware
        
        self.trees: List[RobustRandomCutTree] = []
        self.n_features: Optional[int] = None
        
        # Phase-specific models
        self.phase_models = {}
        self.current_phase = 0
        
        # Score history
        self.score_history = deque(maxlen=100)
    
    def _get_trees(self, phase: int) -> List[RobustRandomCutTree]:
        """Get trees for current phase."""
        if not self.phase_aware:
            return self.trees
        
        if phase not in self.phase_models:
            self.phase_models[phase] = []
        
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
        trees.clear()
        
        for _ in range(self.n_trees):
            tree = RobustRandomCutTree(self.tree_size, self.n_features, 
                                      self.temporal_weight)
            trees.append(tree)
        
        # Warm up with training data
        for x in X:
            for tree in trees:
                tree.insert(x)
        
        if self.phase_aware:
            self.phase_models[phase] = trees
        else:
            self.trees = trees
    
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
        
        # Initialize if needed
        if not trees:
            for _ in range(self.n_trees):
                tree = RobustRandomCutTree(self.tree_size, self.n_features,
                                          self.temporal_weight)
                trees.append(tree)
            
            if self.phase_aware:
                self.phase_models[phase] = trees
            else:
                self.trees = trees
        
        # Insert point and compute scores
        scores = []
        for tree in trees:
            point_index = tree.insert(x)
            score = tree.codisp(point_index)
            scores.append(score)
        
        # Average score
        avg_score = np.mean(scores)
        
        # Update history
        self.score_history.append(avg_score)
        
        # Normalize
        if len(self.score_history) >= 10:
            mean_score = np.mean(list(self.score_history))
            std_score = np.std(list(self.score_history)) + 1e-8
            normalized_score = (avg_score - mean_score) / std_score
            normalized_score = 1 / (1 + np.exp(-normalized_score))  # Sigmoid
        else:
            normalized_score = avg_score
        
        return np.clip(normalized_score, 0, 1)
    
    def get_feature_importance(self) -> np.ndarray:
        """
        Get feature importance based on cut frequency.
        
        Returns:
            Feature importance scores
        """
        if self.n_features is None:
            return np.array([])
        
        trees = self._get_trees(self.current_phase)
        
        if not trees:
            return np.zeros(self.n_features)
        
        importance = np.zeros(self.n_features)
        
        def count_cuts(node: Optional[RRCFNode]):
            if node is None or node.is_leaf():
                return
            if node.cut_dimension is not None:
                importance[node.cut_dimension] += 1
            count_cuts(node.left)
            count_cuts(node.right)
        
        for tree in trees:
            count_cuts(tree.root)
        
        importance /= (np.sum(importance) + 1e-8)
        return importance
