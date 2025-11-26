#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Utility functions for the Adversarial Attack Detection project.
Includes helper functions for setup, printing, and metrics calculation.
"""

import os
import random
from typing import Dict

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    roc_auc_score, confusion_matrix, roc_curve
)

from config import SEED, MODEL_SAVE_DIR


def set_random_seeds(seed: int = SEED) -> None:
    """Set random seeds for reproducibility across all libraries."""
    np.random.seed(seed)
    tf.random.set_seed(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    print(f"✓ Random seeds set to {seed} for reproducibility")


def setup_directories() -> None:
    """Create necessary directories for model storage."""
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    print(f"✓ Model directory created: {MODEL_SAVE_DIR}")


def print_section_header(title: str) -> None:
    """Print a formatted section header for better readability."""
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80)


def print_subsection_header(title: str) -> None:
    """Print a formatted subsection header."""
    print(f"\n--- {title} ---")


def calculate_detection_metrics(y_true: np.ndarray, y_scores: np.ndarray) -> Dict:
    """
    Calculate comprehensive detection metrics including optimal threshold.
    
    Args:
        y_true: Ground truth binary labels (0=clean, 1=adversarial)
        y_scores: Detection scores (higher = more likely adversarial)
    
    Returns:
        Dictionary containing all detection metrics
    """
    # Calculate ROC-AUC
    roc_auc = roc_auc_score(y_true, y_scores)
    
    # Find optimal threshold using Youden's J statistic
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    optimal_idx = np.argmax(tpr - fpr)
    optimal_threshold = thresholds[optimal_idx]
    
    # Get binary predictions
    y_pred = (y_scores > optimal_threshold).astype(int)
    
    # Calculate classification metrics
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='binary'
    )
    accuracy = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    
    return {
        'roc_auc': roc_auc,
        'optimal_threshold': optimal_threshold,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': cm,
        'predictions': y_pred
    }


def print_detection_metrics(metrics: Dict, detector_name: str) -> None:
    """Print detection metrics in a formatted way."""
    print(f"\n{detector_name} Performance:")
    print(f"  ROC-AUC:           {metrics['roc_auc']:.4f}")
    print(f"  Optimal Threshold: {metrics['optimal_threshold']:.6f}")
    print(f"  Accuracy:          {metrics['accuracy']:.4f}")
    print(f"  Precision:         {metrics['precision']:.4f}")
    print(f"  Recall:            {metrics['recall']:.4f}")
    print(f"  F1-Score:          {metrics['f1']:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"  {metrics['confusion_matrix']}")
