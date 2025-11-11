"""
SWaT Dataset Loader
Handles loading and streaming of SWaT ICS data.
"""

import numpy as np
import pandas as pd
from typing import Iterator, Optional, Tuple
from pathlib import Path


class SWaTDataLoader:
    """
    Loads and streams SWaT dataset for online processing.
    
    SWaT (Secure Water Treatment) dataset contains 51 sensor/actuator variables
    sampled at 1 Hz from a water treatment testbed.
    """
    
    def __init__(self, data_path: Optional[str] = None):
        """
        Initialize the data loader.
        
        Args:
            data_path: Path to SWaT dataset CSV file. If None, generates synthetic data.
        """
        self.data_path = data_path
        self.data = None
        self.labels = None
        self.timestamps = None
        self.n_samples = 0
        self.n_features = 51
        
    def load(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Load the complete dataset into memory.
        
        Returns:
            Tuple of (data, labels, timestamps)
        """
        if self.data_path and Path(self.data_path).exists():
            df = pd.read_csv(self.data_path)
            
            # Extract features (exclude timestamp and label columns)
            feature_cols = [col for col in df.columns 
                          if col not in ['Timestamp', 'Normal/Attack', 'timestamp', 'label']]
            self.data = df[feature_cols].values
            
            # Extract labels if available
            label_col = 'Normal/Attack' if 'Normal/Attack' in df.columns else 'label'
            if label_col in df.columns:
                self.labels = (df[label_col] == 'Attack').astype(int).values
            else:
                self.labels = np.zeros(len(df))
            
            # Extract timestamps if available
            ts_col = 'Timestamp' if 'Timestamp' in df.columns else 'timestamp'
            if ts_col in df.columns:
                self.timestamps = pd.to_datetime(df[ts_col]).values
            else:
                self.timestamps = np.arange(len(df))
                
        else:
            # Generate synthetic SWaT-like data for testing
            print("Warning: No data file provided. Generating synthetic data for testing.")
            self.n_samples = 10000
            self.data, self.labels, self.timestamps = self._generate_synthetic_data()
        
        self.n_samples = len(self.data)
        self.n_features = self.data.shape[1]
        
        return self.data, self.labels, self.timestamps
    
    def stream(self, start_idx: int = 0) -> Iterator[Tuple[np.ndarray, int, float]]:
        """
        Stream data samples one at a time for online processing.
        
        Args:
            start_idx: Starting index for streaming
            
        Yields:
            Tuple of (sample, label, timestamp)
        """
        if self.data is None:
            self.load()
        
        for i in range(start_idx, self.n_samples):
            yield self.data[i], self.labels[i], self.timestamps[i]
    
    def _generate_synthetic_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate synthetic SWaT-like data for testing.
        
        Returns:
            Tuple of (data, labels, timestamps)
        """
        n_samples = 10000
        n_features = 51
        
        # Generate base normal behavior with correlations
        np.random.seed(42)
        
        # Create 6 distinct phases with different statistical properties
        phase_length = n_samples // 6
        data_list = []
        
        for phase in range(6):
            # Each phase has different mean and covariance
            mean = np.random.randn(n_features) * (phase + 1)
            cov = np.eye(n_features) * (0.5 + phase * 0.1)
            
            phase_data = np.random.multivariate_normal(
                mean, cov, size=phase_length
            )
            data_list.append(phase_data)
        
        data = np.vstack(data_list)
        
        # Add some anomalies (10% of data)
        n_anomalies = int(0.1 * n_samples)
        anomaly_indices = np.random.choice(n_samples, n_anomalies, replace=False)
        labels = np.zeros(n_samples)
        labels[anomaly_indices] = 1
        
        # Inject anomalies as point outliers or contextual anomalies
        for idx in anomaly_indices:
            if np.random.rand() > 0.5:
                # Point anomaly: large deviation
                data[idx] += np.random.randn(n_features) * 5
            else:
                # Contextual anomaly: wrong phase behavior
                wrong_phase = (idx // phase_length + 3) % 6
                mean = np.random.randn(n_features) * (wrong_phase + 1)
                data[idx] = mean + np.random.randn(n_features) * 0.5
        
        # Generate timestamps (1 Hz sampling)
        timestamps = np.arange(n_samples)
        
        return data, labels, timestamps
    
    def get_batch(self, start_idx: int, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get a batch of data.
        
        Args:
            start_idx: Starting index
            batch_size: Number of samples to retrieve
            
        Returns:
            Tuple of (data_batch, labels_batch, timestamps_batch)
        """
        if self.data is None:
            self.load()
        
        end_idx = min(start_idx + batch_size, self.n_samples)
        return (
            self.data[start_idx:end_idx],
            self.labels[start_idx:end_idx],
            self.timestamps[start_idx:end_idx]
        )
