#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Variational Autoencoder (VAE) implementation.
Custom VAE model with sampling layer and custom training step.
"""

from typing import Tuple

import tensorflow as tf
from tensorflow.keras import layers


class Sampling(layers.Layer):
    """Sampling layer for VAE using reparameterization trick."""
    
    def call(self, inputs):
        z_mean, z_log_var = inputs
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]
        epsilon = tf.keras.backend.random_normal(shape=(batch, dim))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon


class VAE(tf.keras.Model):
    """Variational Autoencoder with custom training step."""
    
    def __init__(self, encoder, decoder, **kwargs):
        super(VAE, self).__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.sampling = Sampling()
        self.total_loss_tracker = tf.keras.metrics.Mean(name="total_loss")
        self.reconstruction_loss_tracker = tf.keras.metrics.Mean(
            name="reconstruction_loss"
        )
        self.kl_loss_tracker = tf.keras.metrics.Mean(name="kl_loss")
    
    def build(self, input_shape):
        if not self.encoder.built:
            self.encoder.build(input_shape)
        latent_dim_value = self.encoder.output_shape[0][1]
        self.sampling.build([(input_shape[0], latent_dim_value), 
                            (input_shape[0], latent_dim_value)])
        super(VAE, self).build(input_shape)
    
    @property
    def metrics(self):
        return [
            self.total_loss_tracker,
            self.reconstruction_loss_tracker,
            self.kl_loss_tracker,
        ]
    
    def call(self, inputs):
        z_mean, z_log_var = self.encoder(inputs)
        z = self.sampling((z_mean, z_log_var))
        reconstruction = self.decoder(z)
        return reconstruction
    
    def train_step(self, data):
        if isinstance(data, tuple):
            x_input = data[0]
        else:
            x_input = data
        
        with tf.GradientTape() as tape:
            z_mean, z_log_var = self.encoder(x_input)
            z = self.sampling((z_mean, z_log_var))
            reconstruction = self.decoder(z)
            reconstruction_loss = tf.reduce_mean(
                tf.reduce_sum(
                    tf.keras.losses.binary_crossentropy(x_input, reconstruction),
                    axis=(1, 2)
                )
            )
            kl_loss = -0.5 * (1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
            kl_loss = tf.reduce_mean(tf.reduce_sum(kl_loss, axis=1))
            total_loss = reconstruction_loss + kl_loss
        
        grads = tape.gradient(total_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        self.total_loss_tracker.update_state(total_loss)
        self.reconstruction_loss_tracker.update_state(reconstruction_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        
        return {
            "loss": self.total_loss_tracker.result(),
            "reconstruction_loss": self.reconstruction_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result(),
        }


def create_vae(input_shape: Tuple = (28, 28, 1), 
               latent_dim: int = 2) -> VAE:
    """
    Create a Variational Autoencoder for probabilistic detection.
    
    Args:
        input_shape: Input image dimensions
        latent_dim: Dimension of latent space
    
    Returns:
        VAE model instance
    """
    # Encoder
    encoder_inputs = tf.keras.Input(shape=input_shape)
    x = layers.Conv2D(32, 3, activation="relu", strides=2, padding="same")(encoder_inputs)
    x = layers.Conv2D(64, 3, activation="relu", strides=2, padding="same")(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    z_mean = layers.Dense(latent_dim, name="z_mean")(x)
    z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)
    
    encoder = tf.keras.Model(encoder_inputs, [z_mean, z_log_var], name="encoder")
    
    # Decoder
    latent_inputs = tf.keras.Input(shape=(latent_dim,))
    x = layers.Dense(7 * 7 * 64, activation="relu")(latent_inputs)
    x = layers.Reshape((7, 7, 64))(x)
    x = layers.Conv2DTranspose(64, 3, activation="relu", strides=2, padding="same")(x)
    x = layers.Conv2DTranspose(32, 3, activation="relu", strides=2, padding="same")(x)
    decoder_outputs = layers.Conv2DTranspose(1, 3, activation="sigmoid", padding="same")(x)
    
    decoder = tf.keras.Model(latent_inputs, decoder_outputs, name="decoder")
    
    # Create VAE
    vae = VAE(encoder, decoder)
    # VAE has custom training step, but compile needs at least an optimizer
    # Using a dummy loss since the actual loss is computed in train_step
    vae.compile(optimizer=tf.keras.optimizers.Adam(), loss=None)
    
    return vae
