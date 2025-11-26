#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Model architectures for adversarial attack detection.
Includes CNN classifier, Autoencoder, Binary Detector, Hybrid Detector, and VAE.
"""

from typing import Tuple

import tensorflow as tf
from tensorflow.keras import layers, models


def create_baseline_cnn(input_shape: Tuple = (28, 28, 1), 
                       num_classes: int = 10) -> models.Model:
    """
    Create a baseline CNN classifier for Fashion-MNIST.
    
    Architecture:
        Conv2D(32) -> MaxPool -> Conv2D(64) -> MaxPool -> 
        Flatten -> Dense(128) -> Dense(10)
    
    Args:
        input_shape: Input image dimensions
        num_classes: Number of output classes
    
    Returns:
        Compiled Keras model
    """
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ], name='baseline_cnn')
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def create_autoencoder(input_shape: Tuple = (28, 28, 1), 
                      latent_dim: int = 64) -> models.Model:
    """
    Create a convolutional autoencoder for reconstruction-based detection.
    
    Architecture:
        Encoder: 28x28x1 -> 14x14x32 -> 7x7x64 -> latent(64)
        Decoder: latent(64) -> 7x7x64 -> 14x14x64 -> 28x28x1
    
    Args:
        input_shape: Input image dimensions
        latent_dim: Dimension of latent space
    
    Returns:
        Compiled Keras model
    """
    inp = layers.Input(shape=input_shape)
    
    # Encoder
    x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(inp)
    x = layers.MaxPooling2D((2, 2), padding='same')(x)
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2, 2), padding='same')(x)
    x = layers.Flatten()(x)
    x = layers.Dense(latent_dim, activation='relu')(x)
    
    # Decoder
    x = layers.Dense(7 * 7 * 64, activation='relu')(x)
    x = layers.Reshape((7, 7, 64))(x)
    x = layers.UpSampling2D((2, 2))(x)
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = layers.UpSampling2D((2, 2))(x)
    x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(x)
    out = layers.Conv2D(1, (3, 3), activation='sigmoid', padding='same')(x)
    
    autoencoder = models.Model(inputs=inp, outputs=out, name='autoencoder')
    autoencoder.compile(optimizer='adam', loss='mse')
    
    return autoencoder


def create_detector_cnn(input_shape: Tuple = (28, 28, 1)) -> models.Model:
    """
    Create a binary CNN detector for clean vs adversarial classification.
    
    Args:
        input_shape: Input image dimensions
    
    Returns:
        Compiled Keras model
    """
    inp = layers.Input(shape=input_shape)
    x = layers.Conv2D(32, (3, 3), activation='relu')(inp)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(64, (3, 3), activation='relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation='relu')(x)
    out = layers.Dense(1, activation='sigmoid')(x)
    
    detector = models.Model(inputs=inp, outputs=out, name='binary_detector')
    detector.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return detector


def create_hybrid_detector(input_shape: Tuple = (1, 1, 1)) -> models.Model:
    """
    Create a hybrid CNN detector using reconstruction errors as features.
    
    Args:
        input_shape: Shape of reconstruction error features
    
    Returns:
        Compiled Keras model
    """
    model = models.Sequential([
        layers.Conv2D(32, (1, 1), activation='relu', 
                     input_shape=input_shape, padding='same'),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ], name='hybrid_detector')
    
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model
