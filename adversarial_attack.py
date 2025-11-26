#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Adversarial attack generation using Fast Gradient Sign Method (FGSM).
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import models

from config import EPSILON, BATCH_SIZE

# Define loss object for FGSM
loss_object = tf.keras.losses.SparseCategoricalCrossentropy()


@tf.function
def create_adversarial_pattern(model: models.Model, 
                              input_image: tf.Tensor, 
                              input_label: tf.Tensor) -> tf.Tensor:
    """
    Create adversarial perturbation using gradient of loss.
    
    Args:
        model: Target model to attack
        input_image: Input image tensor
        input_label: True label tensor
    
    Returns:
        Signed gradient (perturbation direction)
    """
    with tf.GradientTape() as tape:
        tape.watch(input_image)
        prediction = model(input_image)
        loss = loss_object(input_label, prediction)
    
    gradient = tape.gradient(loss, input_image)
    
    if gradient is None:
        tf.print("Warning: Gradient is None, returning zeros")
        return tf.zeros_like(input_image)
    
    signed_grad = tf.sign(gradient)
    return signed_grad


def generate_fgsm_examples(model: models.Model, 
                          x: np.ndarray, 
                          y: np.ndarray,
                          eps: float = EPSILON,
                          batch_size: int = BATCH_SIZE,
                          verbose: bool = True) -> np.ndarray:
    """
    Generate FGSM adversarial examples.
    
    Fast Gradient Sign Method (FGSM):
        x_adv = x + ε × sign(∇_x Loss(x, y_true))
    
    Args:
        model: Model to attack
        x: Input images
        y: True labels
        eps: Perturbation magnitude
        batch_size: Batch size for generation
        verbose: Whether to print progress
    
    Returns:
        Adversarial examples
    """
    x_adv = np.empty_like(x)
    
    # Ensure y is numpy array
    if isinstance(y, pd.Series):
        y = y.values
    
    num_batches = int(np.ceil(x.shape[0] / batch_size))
    
    if verbose:
        print(f"Generating {x.shape[0]:,} adversarial examples (ε={eps:.2f})...")
    
    for i in range(num_batches):
        if verbose and (i % max(1, num_batches // 10) == 0):
            print(f"  Progress: {i+1}/{num_batches} batches")
        
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, x.shape[0])
        
        xb = x[start_idx:end_idx]
        yb = y[start_idx:end_idx]
        
        xb_tf = tf.convert_to_tensor(xb, dtype=tf.float32)
        yb_tf = tf.convert_to_tensor(yb, dtype=tf.int32)
        
        perturbations = create_adversarial_pattern(model, xb_tf, yb_tf).numpy()
        
        # Apply perturbation and clip to valid range
        x_adv_batch = xb + eps * perturbations
        x_adv[start_idx:end_idx] = np.clip(x_adv_batch, 0.0, 1.0)
    
    if verbose:
        print("✓ Adversarial example generation complete")
    
    return x_adv
