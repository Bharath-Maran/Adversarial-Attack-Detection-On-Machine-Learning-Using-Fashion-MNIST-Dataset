#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluation and visualization functions.
Includes Grad-CAM visualization and model persistence.
"""

import os
from typing import Dict

import numpy as np
from tensorflow.keras import models

from config import SEED, MODEL_SAVE_DIR
from utils import print_section_header, print_subsection_header
from visualization import make_gradcam_heatmap, display_gradcam


def visualize_gradcam_samples(adv_trained_cnn: models.Model,
                              x_test: np.ndarray,
                              x_test_adv: np.ndarray,
                              num_samples: int = 3) -> None:
    """Visualize Grad-CAM explanations for clean and adversarial samples."""
    print_section_header("GRAD-CAM VISUALIZATION")
    
    # Get last conv layer name
    conv_layers = [layer.name for layer in adv_trained_cnn.layers 
                   if 'conv' in layer.name.lower()]
    last_conv_layer = conv_layers[-1] if conv_layers else None
    
    if last_conv_layer is None:
        print("Warning: No convolutional layers found, skipping Grad-CAM")
        return
    
    print(f"Using layer: {last_conv_layer}")
    print(f"Generating visualizations for {num_samples} samples...")
    
    # Select random samples
    np.random.seed(SEED)
    indices = np.random.choice(len(x_test), num_samples, replace=False)
    
    # Visualize clean samples
    print_subsection_header("Clean Samples")
    for i, idx in enumerate(indices):
        img = x_test[idx]
        img_array = np.expand_dims(img, axis=0)
        
        preds = adv_trained_cnn.predict(img_array, verbose=0)
        pred_label = np.argmax(preds[0])
        
        heatmap = make_gradcam_heatmap(img_array, adv_trained_cnn, last_conv_layer)
        display_gradcam(img.squeeze(), pred_label, heatmap, f"Clean Sample {i+1}")
    
    # Visualize adversarial samples
    print_subsection_header("Adversarial Samples")
    for i, idx in enumerate(indices):
        img = x_test_adv[idx]
        img_array = np.expand_dims(img, axis=0)
        
        preds = adv_trained_cnn.predict(img_array, verbose=0)
        pred_label = np.argmax(preds[0])
        
        heatmap = make_gradcam_heatmap(img_array, adv_trained_cnn, last_conv_layer)
        display_gradcam(img.squeeze(), pred_label, heatmap, f"Adversarial Sample {i+1}")
    
    print("✓ Grad-CAM visualization complete")


def save_models(baseline: models.Model,
               autoencoder: models.Model,
               detector: models.Model) -> None:
    """Save trained models to disk."""
    print_section_header("MODEL PERSISTENCE")
    
    try:
        baseline.save(os.path.join(MODEL_SAVE_DIR, "baseline_cnn.h5"))
        autoencoder.save(os.path.join(MODEL_SAVE_DIR, "autoencoder.h5"))
        detector.save(os.path.join(MODEL_SAVE_DIR, "binary_detector.h5"))
        print(f"✓ Models saved to '{MODEL_SAVE_DIR}/'")
    except Exception as e:
        print(f"Warning: Could not save models - {e}")


def print_final_summary(results: Dict) -> None:
    """Print comprehensive final summary of all results."""
    print_section_header("COMPREHENSIVE RESULTS SUMMARY")
    
    print("\n📊 BASELINE CNN PERFORMANCE")
    print(f"  Clean Test Accuracy:        {results['baseline_clean_acc']:.4f}")
    print(f"  Adversarial Test Accuracy:  {results['baseline_adv_acc']:.4f}")
    print(f"  Vulnerability:              {(1 - results['baseline_adv_acc']) * 100:.1f}%")
    
    print("\n🔍 DETECTION METHODS COMPARISON")
    print(f"  Autoencoder Detector:")
    print(f"    ROC-AUC: {results['ae_roc_auc']:.4f}  |  F1: {results['ae_f1']:.4f}")
    print(f"  Binary CNN Detector:")
    print(f"    ROC-AUC: {results['bin_roc_auc']:.4f}  |  F1: {results['bin_f1']:.4f}")
    print(f"  VAE Detector:")
    print(f"    ROC-AUC: {results['vae_roc_auc']:.4f}  |  F1: {results['vae_f1']:.4f}")
    print(f"  Hybrid CNN Detector:")
    print(f"    ROC-AUC: {results['hybrid_roc_auc']:.4f}  |  F1: {results['hybrid_f1']:.4f}")
    
    print("\n🛡️  ADVERSARIALLY TRAINED CNN")
    print(f"  Clean Test Accuracy:        {results['adv_trained_clean_acc']:.4f}")
    print(f"  Adversarial Test Accuracy:  {results['adv_trained_adv_acc']:.4f}")
    print(f"  Robustness Improvement:     {(results['adv_trained_adv_acc'] - results['baseline_adv_acc']) * 100:.1f}%")
    
    print("\n✅ KEY FINDINGS")
    print(f"  • Best Detector:     {'Binary CNN' if results['bin_roc_auc'] >= results['ae_roc_auc'] else 'Autoencoder'} (ROC-AUC: {max(results['bin_roc_auc'], results['ae_roc_auc']):.4f})")
    print(f"  • Adversarial Training reduces vulnerability by {(results['adv_trained_adv_acc'] - results['baseline_adv_acc']) / (1 - results['baseline_adv_acc']) * 100:.1f}%")
    print(f"  • Trade-off: {abs(results['baseline_clean_acc'] - results['adv_trained_clean_acc']) * 100:.2f}% clean accuracy loss for robustness")
    
    print("\n" + "=" * 80)
