#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Configuration file for Adversarial Attack Detection project.
Contains all constants and hyperparameters.
"""

import ssl

# Fix SSL certificate verification issue on macOS
ssl._create_default_https_context = ssl._create_unverified_context

# Random seed for reproducibility
SEED = 42

# Training hyperparameters
BATCH_SIZE = 128
BASELINE_EPOCHS = 8
AE_EPOCHS = 8
DETECTOR_EPOCHS = 6
VAE_EPOCHS = 16  # VAE typically needs more epochs

# Adversarial attack parameters
EPSILON = 0.15  # FGSM perturbation magnitude (range: 0.05-0.2)

# Detector training configuration
TRAIN_DETECTOR_SUBSET = 10000  # Subset size for efficient detector training

# Model persistence
MODEL_SAVE_DIR = "saved_models"

# Fashion-MNIST class labels
LABELS = {
    0: "T-shirt/top", 1: "Trouser", 2: "Pullover", 3: "Dress", 4: "Coat",
    5: "Sandal", 6: "Shirt", 7: "Sneaker", 8: "Bag", 9: "Ankle boot"
}
