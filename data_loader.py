#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Data loading and preprocessing module.
Handles Fashion-MNIST dataset loading and visualization.
"""

from typing import Tuple

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import fashion_mnist

from config import LABELS
from utils import print_section_header


def load_and_preprocess_data() -> Tuple:
    """
    Load Fashion-MNIST dataset and preprocess images.
    
    Returns:
        Tuple of (x_train, y_train, x_test, y_test, target_names)
    """
    print_section_header("DATA LOADING AND PREPROCESSING")
    
    # Load dataset
    print("Loading Fashion-MNIST dataset...")
    (x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()
    
    # Normalize pixel values to [0, 1]
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    
    # Add channel dimension for CNN compatibility (28, 28) -> (28, 28, 1)
    x_train = np.expand_dims(x_train, -1)
    x_test = np.expand_dims(x_test, -1)
    
    # Get target names
    target_names = list(LABELS.values())
    
    # Print dataset information
    print(f"✓ Dataset loaded successfully")
    print(f"  Training samples:   {x_train.shape[0]:,}")
    print(f"  Test samples:       {x_test.shape[0]:,}")
    print(f"  Image dimensions:   {x_train.shape[1:3]}")
    print(f"  Number of classes:  {len(LABELS)}")
    print(f"  Pixel value range:  [{x_train.min():.2f}, {x_train.max():.2f}]")
    
    return x_train, y_train, x_test, y_test, target_names


def visualize_dataset_samples(x_train: np.ndarray, y_train: np.ndarray,
                              x_test: np.ndarray, y_test: np.ndarray) -> None:
    """Visualize sample images from training and test sets."""
    print("\nVisualizing sample images...")
    
    plt.figure(figsize=(12, 8))
    
    # Training samples
    for i in range(5):
        plt.subplot(2, 5, i + 1)
        plt.imshow(x_train[i].squeeze(), cmap='gray')
        plt.title(f"Train: {LABELS[y_train[i]]}")
        plt.axis('off')
    
    # Test samples
    for i in range(5):
        plt.subplot(2, 5, i + 6)
        plt.imshow(x_test[i].squeeze(), cmap='gray')
        plt.title(f"Test: {LABELS[y_test[i]]}")
        plt.axis('off')
    
    plt.suptitle("Sample Images from Fashion-MNIST Dataset", fontsize=14)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()
