#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Grad-CAM visualization for model interpretability.
"""

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import models

from config import LABELS


def make_gradcam_heatmap(img_array: np.ndarray, 
                        model: models.Model,
                        last_conv_layer_name: str,
                        pred_index: int = None) -> np.ndarray:
    """
    Generate Grad-CAM heatmap for model interpretability.
    
    Args:
        img_array: Input image
        model: Model to explain
        last_conv_layer_name: Name of last convolutional layer
        pred_index: Class index to explain (None = top prediction)
    
    Returns:
        Heatmap array
    """
    # Get the last convolutional layer output and model output
    last_conv_layer = model.get_layer(last_conv_layer_name)
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[last_conv_layer.output, model.outputs[0]]
    )
    
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]
    
    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.reduce_max(heatmap)
    
    return heatmap.numpy()


def display_gradcam(img_original: np.ndarray,
                   pred_label: int,
                   heatmap: np.ndarray,
                   title: str) -> None:
    """Display Grad-CAM visualization with original image and heatmap."""
    # Rescale heatmap
    heatmap_255 = np.uint8(255 * heatmap)
    
    # Colorize heatmap
    jet = plt.colormaps["jet"]
    jet_colors = jet(np.arange(256))
    jet_heatmap_pil = tf.keras.preprocessing.image.array_to_img(jet_colors[heatmap_255])
    jet_heatmap_pil = jet_heatmap_pil.resize((img_original.shape[1], img_original.shape[0]))
    jet_heatmap_rgba = tf.keras.preprocessing.image.img_to_array(jet_heatmap_pil)
    
    # Prepare original image for blending
    img_rgb = np.stack([img_original, img_original, img_original], axis=-1) * 255.0
    alpha_channel = np.ones_like(img_original, dtype=np.float32) * 255.0
    img_rgba = np.concatenate([img_rgb, alpha_channel[..., np.newaxis]], axis=-1)
    
    # Blend images
    superimposed = img_rgba * 0.6 + jet_heatmap_rgba * 0.4
    superimposed_img = tf.keras.preprocessing.image.array_to_img(superimposed)
    
    # Display
    plt.figure(figsize=(10, 5))
    
    plt.subplot(1, 3, 1)
    plt.imshow(img_original, cmap='gray')
    plt.title(f"Original\nPred: {LABELS[pred_label]}")
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(heatmap, cmap='jet')
    plt.title("Grad-CAM Heatmap")
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.imshow(superimposed_img)
    plt.title("Superimposed")
    plt.axis('off')
    
    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.show()
