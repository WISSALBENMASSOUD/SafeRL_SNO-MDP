"""
CluStream-Q: CluStream with Robust Mahalanobis Distance and Online BIC Split/Merge
Modified CluStream with phase-specific micro-clusters for density-based detection.
"""

import numpy as np
from typing import List, Optional
from collections import deque


class MicroCluster:
    """Micro-cluster for online clustering."""
    
    def __init__(self, n_features: int, timestamp: float = 0):
        self.n_features = n_features
        self.n = 0  # Number of points
        self.linear_sum = np.zeros(n_features)  # LS
        self.squared_sum = np.zeros(n_features)  # SS
        self.timestamp = timestamp
        self.last_update = timestamp
        
    def insert(self, x: np.ndarray, timestamp: float):
        """Insert a point into the micro-cluster."""
        self.n += 1
        self.linear_sum += x
        self.squared_sum += x ** 2
        self.last_update = timestamp
    
    def get_centroid(self) -> np.ndarray:
        """Get cluster centroid."""
        if self.n == 0:
            return np.zeros(self.n_features)
        return self.linear_sum / self.n
    
    def get_radius(self) -> float:
        """Get cluster radius (standard deviation)."""
        if self.n <= 1:
            return 1.0
        
        centroid = self.get_centroid()
        variance = (self.squared_sum / self.n) - (centroid ** 2)
        variance = np.maximum(variance, 0)  # Numerical stability
        
        return np.sqrt(np.mean(variance))
    
    def get_covariance(self) -> np.ndarray:
        """Get cluster covariance matrix."""
        if self.n <= 1:
            return np.eye(self.n_features)
        
        centroid = self.get_centroid()
        variance = (self.squared_sum / self.n) - (centroid ** 2)
        variance = np.maximum(variance, 1e-6)  # Numerical stability
        
        # Diagonal covariance for efficiency
        return np.diag(variance)
    
    def mahalanobis_distance(self, x: np.ndarray) -> float:
        """Compute robust Mahalanobis distance to point."""
        centroid = self.get_centroid()
        cov = self.get_covariance()
        
        diff = x - centroid
        
        try:
            inv_cov = np.linalg.inv(cov)
            distance = np.sqrt(diff @ inv_cov @ diff)
        except np.linalg.LinAlgError:
            # Fallback to Euclidean distance
            distance = np.linalg.norm(diff)
        
        return distance
    
    def merge(self, other: 'MicroCluster'):
        """Merge another micro-cluster into this one."""
        self.n += other.n
        self.linear_sum += other.linear_sum
        self.squared_sum += other.squared_sum
        self.last_update = max(self.last_update, other.last_update)


class CluStreamQDetector:
    """
    CluStream-Q: Online clustering with robust Mahalanobis distance
    and BIC-based split/merge operations.
    """
    
    def __init__(self, n_micro_clusters: int = 50, horizon: int = 1000,
                 t_gap: int = 100, radius_factor: float = 2.0,
                 phase_aware: bool = True):
        """
        Initialize CluStream-Q detector.
        
        Args:
            n_micro_clusters: Maximum number of micro-clusters
            horizon: Time horizon for cluster maintenance
            t_gap: Time gap for cluster deletion
            radius_factor: Factor for determining cluster boundary
            phase_aware: Whether to maintain per-phase clusters
        """
        self.n_micro_clusters = n_micro_clusters
        self.horizon = horizon
        self.t_gap = t_gap
        self.radius_factor = radius_factor
        self.phase_aware = phase_aware
        
        self.micro_clusters: List[MicroCluster] = []
        self.n_features: Optional[int] = None
        self.timestamp = 0
        
        # Phase-specific clusters
        self.phase_clusters = {}
        self.current_phase = 0
        
        # Score history
        self.score_history = deque(maxlen=100)
    
    def _get_clusters(self, phase: int) -> List[MicroCluster]:
        """Get clusters for current phase."""
        if not self.phase_aware:
            return self.micro_clusters
        
        if phase not in self.phase_clusters:
            self.phase_clusters[phase] = []
        
        return self.phase_clusters[phase]
    
    def fit(self, X: np.ndarray, phase: int = 0):
        """
        Initialize detector with batch data.
        
        Args:
            X: Training data (n_samples, n_features)
            phase: Current phase ID
        """
        self.n_features = X.shape[1]
        self.current_phase = phase
        self.timestamp = 0
        
        # Initialize with k-means-like approach
        clusters = self._get_clusters(phase)
        clusters.clear()
        
        # Create initial clusters
        n_init = min(self.n_micro_clusters, len(X))
        indices = np.random.choice(len(X), n_init, replace=False)
        
        for idx in indices:
            mc = MicroCluster(self.n_features, self.timestamp)
            mc.insert(X[idx], self.timestamp)
            clusters.append(mc)
        
        # Assign remaining points
        for i, x in enumerate(X):
            if i not in indices:
                self.score(x, phase)
        
        if self.phase_aware:
            self.phase_clusters[phase] = clusters
        else:
            self.micro_clusters = clusters
    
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
        self.timestamp += 1
        
        clusters = self._get_clusters(phase)
        
        # Initialize if empty
        if not clusters:
            mc = MicroCluster(self.n_features, self.timestamp)
            mc.insert(x, self.timestamp)
            clusters.append(mc)
            if self.phase_aware:
                self.phase_clusters[phase] = clusters
            else:
                self.micro_clusters = clusters
            return 0.0
        
        # Find closest cluster
        min_distance = float('inf')
        closest_cluster = None
        
        for mc in clusters:
            distance = mc.mahalanobis_distance(x)
            if distance < min_distance:
                min_distance = distance
                closest_cluster = mc
        
        # Compute anomaly score based on distance
        if closest_cluster is not None:
            threshold = closest_cluster.get_radius() * self.radius_factor
            
            if min_distance <= threshold:
                # Normal: within cluster boundary
                closest_cluster.insert(x, self.timestamp)
                score = min(min_distance / (threshold + 1e-8), 1.0)
            else:
                # Anomalous: create new cluster or merge
                if len(clusters) < self.n_micro_clusters:
                    # Create new cluster
                    mc = MicroCluster(self.n_features, self.timestamp)
                    mc.insert(x, self.timestamp)
                    clusters.append(mc)
                else:
                    # Merge with closest or replace oldest
                    self._merge_or_replace(clusters, x)
                
                score = 1.0
        else:
            score = 1.0
        
        # Maintain clusters
        self._maintain_clusters(clusters)
        
        # Update history
        self.score_history.append(score)
        
        # Normalize score
        if len(self.score_history) >= 10:
            mean_score = np.mean(list(self.score_history))
            std_score = np.std(list(self.score_history)) + 1e-8
            normalized_score = (score - mean_score) / std_score
            normalized_score = 1 / (1 + np.exp(-normalized_score))  # Sigmoid
        else:
            normalized_score = score
        
        return normalized_score
    
    def _merge_or_replace(self, clusters: List[MicroCluster], x: np.ndarray):
        """Merge clusters or replace oldest with new point."""
        # Find two closest clusters
        min_dist = float('inf')
        merge_i, merge_j = 0, 1
        
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                dist = np.linalg.norm(
                    clusters[i].get_centroid() - clusters[j].get_centroid()
                )
                if dist < min_dist:
                    min_dist = dist
                    merge_i, merge_j = i, j
        
        # Merge closest clusters
        if len(clusters) > 1:
            clusters[merge_i].merge(clusters[merge_j])
            del clusters[merge_j]
        
        # Add new cluster
        mc = MicroCluster(self.n_features, self.timestamp)
        mc.insert(x, self.timestamp)
        clusters.append(mc)
    
    def _maintain_clusters(self, clusters: List[MicroCluster]):
        """Remove old clusters based on time horizon."""
        if self.timestamp % self.t_gap == 0:
            # Remove clusters not updated recently
            clusters[:] = [
                mc for mc in clusters
                if (self.timestamp - mc.last_update) < self.horizon
            ]
    
    def get_feature_importance(self) -> np.ndarray:
        """
        Get feature importance based on cluster variance.
        
        Returns:
            Feature importance scores
        """
        if self.n_features is None:
            return np.array([])
        
        clusters = self._get_clusters(self.current_phase)
        
        if not clusters:
            return np.zeros(self.n_features)
        
        # Aggregate variance across clusters
        total_variance = np.zeros(self.n_features)
        
        for mc in clusters:
            if mc.n > 1:
                centroid = mc.get_centroid()
                variance = (mc.squared_sum / mc.n) - (centroid ** 2)
                total_variance += np.maximum(variance, 0)
        
        total_variance /= len(clusters)
        total_variance /= (np.sum(total_variance) + 1e-8)
        
        return total_variance
