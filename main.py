#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Main execution script for Adversarial Attack Detection in Machine Learning.

This is the entry point that orchestrates the entire pipeline:
1. Data loading and preprocessing
2. Baseline CNN training and evaluation
3. Adversarial attack generation (FGSM)
4. Multiple detection methods (Autoencoder, Binary CNN, VAE, Hybrid)
5. Adversarial training for robustness
6. Grad-CAM visualization
7. Model persistence and final summary

Author: [Your Name]
Date: November 2025
Dataset: Fashion-MNIST (60k training, 10k test images)
"""

from utils import set_random_seeds, setup_directories, print_section_header
from data_loader import load_and_preprocess_data, visualize_dataset_samples
from training import (
    train_baseline_cnn, evaluate_classifier, train_autoencoder,
    evaluate_autoencoder_detector, train_binary_detector,
    evaluate_binary_detector, train_vae_detector, evaluate_vae_detector,
    train_adversarially_robust_cnn, train_hybrid_detector,
    evaluate_hybrid_detector
)
from adversarial_attack import generate_fgsm_examples
from evaluation import visualize_gradcam_samples, save_models, print_final_summary
from config import EPSILON


def main():
    """Main execution pipeline for adversarial attack detection project."""
    print("\n" + "=" * 80)
    print("  ADVERSARIAL ATTACK DETECTION IN MACHINE LEARNING")
    print("  Dataset: Fashion-MNIST")
    print("=" * 80)
    
    # Setup
    set_random_seeds()
    setup_directories()
    
    # Load and preprocess data
    x_train, y_train, x_test, y_test, target_names = load_and_preprocess_data()
    visualize_dataset_samples(x_train, y_train, x_test, y_test)
    
    # Train baseline CNN
    baseline = train_baseline_cnn(x_train, y_train)
    baseline_clean_acc = evaluate_classifier(baseline, x_test, y_test, target_names, "Clean Test")
    
    # Generate adversarial examples
    print_section_header("ADVERSARIAL ATTACK GENERATION")
    x_test_adv = generate_fgsm_examples(baseline, x_test, y_test, eps=EPSILON)
    baseline_adv_acc = evaluate_classifier(baseline, x_test_adv, y_test, target_names, "Adversarial Test")
    
    # Detection Method 1: Autoencoder
    autoencoder = train_autoencoder(x_train)
    ae_results = evaluate_autoencoder_detector(autoencoder, x_test, x_test_adv)
    
    # Detection Method 2: Binary CNN
    detector = train_binary_detector(baseline, x_train, y_train)
    bin_results = evaluate_binary_detector(detector, x_test, x_test_adv)
    
    # Detection Method 3: VAE
    vae = train_vae_detector(x_train)
    vae_results = evaluate_vae_detector(vae, x_test, x_test_adv)
    
    # Detection Method 4: Hybrid CNN
    hybrid_detector = train_hybrid_detector(ae_results['mse_clean'], ae_results['mse_adv'])
    hybrid_results = evaluate_hybrid_detector(hybrid_detector, ae_results['mse_clean'], ae_results['mse_adv'])
    
    # Defense Method: Adversarial Training
    adv_trained_cnn = train_adversarially_robust_cnn(baseline, x_train, y_train)
    adv_trained_clean_acc = evaluate_classifier(adv_trained_cnn, x_test, y_test, target_names, "Clean Test (Robust CNN)")
    adv_trained_adv_acc = evaluate_classifier(adv_trained_cnn, x_test_adv, y_test, target_names, "Adversarial Test (Robust CNN)")
    
    # Visualization
    visualize_gradcam_samples(adv_trained_cnn, x_test, x_test_adv, num_samples=3)
    
    # Save models
    save_models(baseline, autoencoder, detector)
    
    # Final summary
    results = {
        'baseline_clean_acc': baseline_clean_acc,
        'baseline_adv_acc': baseline_adv_acc,
        'ae_roc_auc': ae_results['metrics']['roc_auc'],
        'ae_f1': ae_results['metrics']['f1'],
        'bin_roc_auc': bin_results['roc_auc'],
        'bin_f1': bin_results['f1'],
        'vae_roc_auc': vae_results['roc_auc'],
        'vae_f1': vae_results['f1'],
        'hybrid_roc_auc': hybrid_results['roc_auc'],
        'hybrid_f1': hybrid_results['f1'],
        'adv_trained_clean_acc': adv_trained_clean_acc,
        'adv_trained_adv_acc': adv_trained_adv_acc
    }
    
    print_final_summary(results)
    
    print("\n✅ Project execution complete!")


if __name__ == "__main__":
    main()
