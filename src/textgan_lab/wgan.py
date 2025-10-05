"""
Wasserstein GAN with Gradient Penalty for Text Generation

This module provides functions for implementing Wasserstein GAN with gradient penalty,
which improves training stability for text generation GANs.
"""

import torch
import torch.nn as nn
import torch.autograd as autograd
import numpy as np

def compute_gradient_penalty(discriminator, real_samples, fake_samples, device):
    """
    Compute gradient penalty for Wasserstein GAN with gradient penalty (WGAN-GP).
    
    Args:
        discriminator (nn.Module): Discriminator model
        real_samples (torch.Tensor): Real text samples
        fake_samples (torch.Tensor): Generated text samples
        device (torch.device): Device to run the computation on
        
    Returns:
        torch.Tensor: Gradient penalty
    """
    # Random weight for interpolation
    alpha = torch.rand(real_samples.size(0), 1, 1, device=device)
    
    # Get random interpolation between real and fake samples
    interpolates = alpha * real_samples + (1 - alpha) * fake_samples
    interpolates = interpolates.requires_grad_(True)
    
    # Get discriminator output for interpolated samples
    d_interpolates = discriminator(interpolates)
    
    # Get gradients with respect to inputs
    gradients = autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=torch.ones_like(d_interpolates, device=device),
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]
    
    # Flatten gradients to easily calculate the norm per example
    gradients = gradients.view(gradients.size(0), -1)
    
    # Calculate gradient penalty
    gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
    
    return gradient_penalty

def wasserstein_loss(y_pred, y_true):
    """
    Wasserstein loss for WGAN.
    
    For real samples, y_true = 1, and we want to maximize the discriminator output.
    For fake samples, y_true = -1, and we want to minimize the discriminator output.
    
    Args:
        y_pred (torch.Tensor): Discriminator predictions
        y_true (torch.Tensor): Target values (1 for real, -1 for fake)
        
    Returns:
        torch.Tensor: Wasserstein loss
    """
    return -torch.mean(y_pred * y_true)

class WGANLoss:
    """
    Wasserstein GAN loss with gradient penalty.
    """
    
    def __init__(self, lambda_gp=10.0):
        """
        Initialize the WGAN loss.
        
        Args:
            lambda_gp (float): Gradient penalty coefficient
        """
        self.lambda_gp = lambda_gp
    
    def discriminator_loss(self, discriminator, real_samples, fake_samples, real_masks, fake_masks, device):
        """
        Calculate discriminator loss for WGAN-GP.
        
        Args:
            discriminator (nn.Module): Discriminator model
            real_samples (torch.Tensor): Real text samples
            fake_samples (torch.Tensor): Generated text samples
            real_masks (torch.Tensor): Attention masks for real samples
            fake_masks (torch.Tensor): Attention masks for fake samples
            device (torch.device): Device to run the computation on
            
        Returns:
            torch.Tensor: Discriminator loss
        """
        # Get discriminator outputs
        real_pred = discriminator(real_samples, real_masks)
        fake_pred = discriminator(fake_samples, fake_masks)
        
        # Create target tensors
        real_target = torch.ones_like(real_pred, device=device)
        fake_target = -torch.ones_like(fake_pred, device=device)
        
        # Calculate Wasserstein loss
        real_loss = wasserstein_loss(real_pred, real_target)
        fake_loss = wasserstein_loss(fake_pred, fake_target)
        
        # Calculate gradient penalty
        gp = compute_gradient_penalty(discriminator, real_samples, fake_samples, device)
        
        # Total discriminator loss
        d_loss = real_loss + fake_loss + self.lambda_gp * gp
        
        return d_loss, real_loss, fake_loss, gp
    
    def generator_loss(self, discriminator_output):
        """
        Calculate generator loss for WGAN.
        
        Args:
            discriminator_output (torch.Tensor): Discriminator output for generated samples
            
        Returns:
            torch.Tensor: Generator loss
        """
        # For generator, we want to maximize discriminator output for fake samples
        # Since we're minimizing, we negate the mean
        return -torch.mean(discriminator_output)
