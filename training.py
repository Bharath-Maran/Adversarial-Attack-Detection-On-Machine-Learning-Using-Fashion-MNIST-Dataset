#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Training functions for all models.
Includes baseline CNN, autoencoder, detectors, VAE, and adversarial training.
"""

import time
from typing import List, Dict

import numpy as np
from tensorflow.keras import models
from sklearn.metrics import (
    accuracy_score, classification_report,
    precision_recall_fscore_support, roc_auc_score, confusion_matrix
)

from config import (
    BASELINE_EPOCHS, BATCH_SIZE, AE_EPOCHS, DETECTOR_EPOCHS,
    VAE_EPOCHS, EPSILON, TRAIN_DETECTOR_SUBSET
)
from models import (
    create_baseline_cnn, create_autoencoder,
    create_detector_cnn, create_hybrid_detector
)
from vae_model import create_vae, VAE
from adversarial_attack import generate_fgsm_examples
from utils import (
    print_section_header, print_subsection_header,
    calculate_detection_metrics, print_detection_metrics
)


def train_baseline_cnn(x_train: np.ndarray, y_train: np.ndarray) -> models.Model:
    """Train baseline CNN classifier."""
    print_section_header("BASELINE CNN TRAINING")
    
    model = create_baseline_cnn()
    print("Model architecture:")
    model.summary()
    
    print(f"\nTraining for {BASELINE_EPOCHS} epochs...")
    start_time = time.time()
    
    model.fit(
        x_train, y_train,
        epochs=BASELINE_EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1,
        verbose=2
    )
    
    training_time = time.time() - start_time
    print(f"✓ Training completed in {training_time:.2f} seconds")
    
    return model


def evaluate_classifier(model: models.Model,
                       x: np.ndarray,
                       y: np.ndarray,
                       target_names: List[str],
                       dataset_name: str = "Test") -> float:
    """Evaluate classifier and print detailed metrics."""
    print_subsection_header(f"{dataset_name} Set Evaluation")
    
    probs = model.predict(x, batch_size=BATCH_SIZE, verbose=0)
    preds = np.argmax(probs, axis=1)
    accuracy = accuracy_score(y, preds)
    
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y, preds, target_names=target_names))
    
    return accuracy


def train_autoencoder(x_train: np.ndarray) -> models.Model:
    """Train autoencoder on clean images."""
    print_section_header("AUTOENCODER TRAINING")
    
    model = create_autoencoder()
    print("Model architecture:")
    model.summary()
    
    print(f"\nTraining for {AE_EPOCHS} epochs on clean images...")
    model.fit(
        x_train, x_train,
        epochs=AE_EPOCHS,
        batch_size=256,
        validation_split=0.1,
        verbose=2
    )
    
    print("✓ Autoencoder training complete")
    return model


def evaluate_autoencoder_detector(autoencoder: models.Model,
                                  x_test: np.ndarray,
                                  x_test_adv: np.ndarray) -> Dict:
    """Evaluate autoencoder as adversarial detector using reconstruction error."""
    print_section_header("AUTOENCODER DETECTOR EVALUATION")
    
    # Calculate reconstruction errors
    print("Computing reconstruction errors...")
    recon_clean = autoencoder.predict(x_test, batch_size=BATCH_SIZE, verbose=0)
    recon_adv = autoencoder.predict(x_test_adv, batch_size=BATCH_SIZE, verbose=0)
    
    mse_clean = np.mean((recon_clean - x_test) ** 2, axis=(1, 2, 3))
    mse_adv = np.mean((recon_adv - x_test_adv) ** 2, axis=(1, 2, 3))
    
    # Prepare detection data
    y_true = np.concatenate([
        np.zeros(len(mse_clean), dtype=int),
        np.ones(len(mse_adv), dtype=int)
    ])
    scores = np.concatenate([mse_clean, mse_adv])
    
    # Calculate metrics
    metrics = calculate_detection_metrics(y_true, scores)
    print_detection_metrics(metrics, "Autoencoder Detector")
    
    return {'metrics': metrics, 'mse_clean': mse_clean, 'mse_adv': mse_adv}


def train_binary_detector(baseline: models.Model,
                          x_train: np.ndarray,
                          y_train: np.ndarray) -> models.Model:
    """Train binary CNN detector on subset of data."""
    print_section_header("BINARY CNN DETECTOR TRAINING")
    
    # Prepare training data
    print(f"Preparing detector training data (subset size: {TRAIN_DETECTOR_SUBSET:,})...")
    subset = min(TRAIN_DETECTOR_SUBSET, len(x_train))
    x_train_small = x_train[:subset]
    y_train_small = y_train[:subset]
    
    # Generate adversarial examples for subset
    x_train_adv_small = generate_fgsm_examples(
        baseline, x_train_small, y_train_small,
        eps=EPSILON, verbose=False
    )
    
    # Combine clean and adversarial
    X_det_train = np.concatenate([x_train_small, x_train_adv_small], axis=0)
    y_det_train = np.concatenate([
        np.zeros(len(x_train_small), dtype=int),
        np.ones(len(x_train_adv_small), dtype=int)
    ])
    
    # Shuffle
    perm = np.random.permutation(len(X_det_train))
    X_det_train = X_det_train[perm]
    y_det_train = y_det_train[perm]
    
    print(f"✓ Training data prepared: {len(X_det_train):,} samples")
    
    # Train detector
    detector = create_detector_cnn()
    print("\nTraining binary detector...")
    detector.fit(
        X_det_train, y_det_train,
        epochs=DETECTOR_EPOCHS,
        batch_size=128,
        validation_split=0.1,
        verbose=2
    )
    
    print("✓ Binary detector training complete")
    return detector


def evaluate_binary_detector(detector: models.Model,
                             x_test: np.ndarray,
                             x_test_adv: np.ndarray) -> Dict:
    """Evaluate binary detector performance."""
    print_section_header("BINARY DETECTOR EVALUATION")
    
    # Prepare test data
    X_det_test = np.concatenate([x_test, x_test_adv], axis=0)
    y_det_test = np.concatenate([
        np.zeros(len(x_test), dtype=int),
        np.ones(len(x_test_adv), dtype=int)
    ])
    
    # Get predictions
    detector_probs = detector.predict(X_det_test, batch_size=BATCH_SIZE, verbose=0).ravel()
    
    # Calculate metrics using 0.5 threshold (standard for binary classification)
    detector_preds = (detector_probs > 0.5).astype(int)
    accuracy = accuracy_score(y_det_test, detector_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_det_test, detector_preds, average='binary'
    )
    roc_auc = roc_auc_score(y_det_test, detector_probs)
    cm = confusion_matrix(y_det_test, detector_preds)
    
    print(f"\nBinary Detector Performance:")
    print(f"  Accuracy:   {accuracy:.4f}")
    print(f"  Precision:  {precision:.4f}")
    print(f"  Recall:     {recall:.4f}")
    print(f"  F1-Score:   {f1:.4f}")
    print(f"  ROC-AUC:    {roc_auc:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"  {cm}")
    
    return {'accuracy': accuracy, 'precision': precision, 'recall': recall,
            'f1': f1, 'roc_auc': roc_auc, 'confusion_matrix': cm}


def train_vae_detector(x_train: np.ndarray) -> VAE:
    """Train VAE for probabilistic detection."""
    print_section_header("VAE TRAINING")
    
    vae = create_vae()
    
    print(f"Training VAE for {VAE_EPOCHS} epochs...")
    # VAE uses custom train_step, so we only pass input data
    # Note: validation_split is removed because VAE has custom loss computation
    vae.fit(
        x_train,
        epochs=VAE_EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=2
    )
    
    print("✓ VAE training complete")
    return vae


def evaluate_vae_detector(vae: VAE,
                         x_test: np.ndarray,
                         x_test_adv: np.ndarray) -> Dict:
    """Evaluate VAE as adversarial detector."""
    print_section_header("VAE DETECTOR EVALUATION")
    
    # Calculate reconstruction errors
    print("Computing VAE reconstruction errors...")
    recon_clean_vae = vae.predict(x_test, batch_size=BATCH_SIZE, verbose=0)
    recon_adv_vae = vae.predict(x_test_adv, batch_size=BATCH_SIZE, verbose=0)
    
    mse_clean_vae = np.mean((recon_clean_vae - x_test) ** 2, axis=(1, 2, 3))
    mse_adv_vae = np.mean((recon_adv_vae - x_test_adv) ** 2, axis=(1, 2, 3))
    
    # Prepare detection data
    y_true = np.concatenate([
        np.zeros(len(mse_clean_vae), dtype=int),
        np.ones(len(mse_adv_vae), dtype=int)
    ])
    scores = np.concatenate([mse_clean_vae, mse_adv_vae])
    
    # Calculate metrics
    metrics = calculate_detection_metrics(y_true, scores)
    print_detection_metrics(metrics, "VAE Detector")
    
    return metrics


def train_adversarially_robust_cnn(baseline: models.Model,
                                   x_train: np.ndarray,
                                   y_train: np.ndarray) -> models.Model:
    """Train CNN with adversarial training for robustness."""
    print_section_header("ADVERSARIAL TRAINING")
    
    # Generate adversarial training set
    print("Generating adversarial training set...")
    x_train_adv = generate_fgsm_examples(baseline, x_train, y_train, eps=EPSILON)
    
    # Combine clean and adversarial
    print("Combining clean and adversarial training data...")
    x_train_combined = np.concatenate([x_train, x_train_adv], axis=0)
    y_train_combined = np.concatenate([y_train, y_train], axis=0)
    
    # Shuffle
    perm = np.random.permutation(len(x_train_combined))
    x_train_combined = x_train_combined[perm]
    y_train_combined = y_train_combined[perm]
    
    print(f"✓ Combined dataset: {len(x_train_combined):,} samples")
    
    # Create and train robust model
    adv_trained_cnn = create_baseline_cnn()
    print(f"\nTraining adversarially robust CNN for {BASELINE_EPOCHS} epochs...")
    start_time = time.time()
    
    adv_trained_cnn.fit(
        x_train_combined, y_train_combined,
        epochs=BASELINE_EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1,
        verbose=2
    )
    
    training_time = time.time() - start_time
    print(f"✓ Adversarial training completed in {training_time:.2f} seconds")
    
    return adv_trained_cnn


def train_hybrid_detector(mse_clean: np.ndarray, mse_adv: np.ndarray) -> models.Model:
    """Train hybrid detector using reconstruction errors."""
    print_section_header("HYBRID CNN DETECTOR TRAINING")
    
    # Prepare features (reshape MSE to CNN input format)
    print("Preparing hybrid detector features...")
    x_det_hybrid = np.concatenate([mse_clean, mse_adv], axis=0).reshape(-1, 1, 1, 1)
    y_det_hybrid = np.concatenate([
        np.zeros(len(mse_clean), dtype=int),
        np.ones(len(mse_adv), dtype=int)
    ])
    
    print(f"✓ Feature shape: {x_det_hybrid.shape}")
    
    # Train detector
    hybrid_detector = create_hybrid_detector(input_shape=x_det_hybrid.shape[1:])
    print("\nTraining hybrid detector...")
    hybrid_detector.fit(
        x_det_hybrid, y_det_hybrid,
        epochs=DETECTOR_EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1,
        verbose=2
    )
    
    print("✓ Hybrid detector training complete")
    return hybrid_detector


def evaluate_hybrid_detector(hybrid_detector: models.Model,
                             mse_clean: np.ndarray,
                             mse_adv: np.ndarray) -> Dict:
    """Evaluate hybrid detector performance."""
    print_section_header("HYBRID DETECTOR EVALUATION")
    
    # Prepare test data
    x_det_hybrid = np.concatenate([mse_clean, mse_adv], axis=0).reshape(-1, 1, 1, 1)
    y_det_hybrid = np.concatenate([
        np.zeros(len(mse_clean), dtype=int),
        np.ones(len(mse_adv), dtype=int)
    ])
    
    # Get predictions
    hybrid_probs = hybrid_detector.predict(x_det_hybrid, batch_size=BATCH_SIZE, verbose=0).ravel()
    hybrid_preds = (hybrid_probs > 0.5).astype(int)
    
    # Calculate metrics
    accuracy = accuracy_score(y_det_hybrid, hybrid_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_det_hybrid, hybrid_preds, average='binary'
    )
    roc_auc = roc_auc_score(y_det_hybrid, hybrid_probs)
    cm = confusion_matrix(y_det_hybrid, hybrid_preds)
    
    print(f"\nHybrid Detector Performance:")
    print(f"  Accuracy:   {accuracy:.4f}")
    print(f"  Precision:  {precision:.4f}")
    print(f"  Recall:     {recall:.4f}")
    print(f"  F1-Score:   {f1:.4f}")
    print(f"  ROC-AUC:    {roc_auc:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"  {cm}")
    
    return {'accuracy': accuracy, 'precision': precision, 'recall': recall,
            'f1': f1, 'roc_auc': roc_auc, 'confusion_matrix': cm}
