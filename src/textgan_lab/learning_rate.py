"""
Adaptive Learning Rate Scheduler for GAN Text Generation

This module implements adaptive learning rate scheduling strategies
specifically designed for GAN training stability.
"""

import torch
from torch.optim.lr_scheduler import _LRScheduler
import math

class CosineWarmupScheduler(_LRScheduler):
    """
    Cosine learning rate scheduler with warmup.
    
    This scheduler combines initial warmup with cosine annealing,
    which has been shown to improve GAN training stability.
    """
    
    def __init__(
        self,
        optimizer,
        warmup_steps,
        total_steps,
        min_lr=1e-7,
        last_epoch=-1
    ):
        """
        Initialize the scheduler.
        
        Args:
            optimizer: PyTorch optimizer
            warmup_steps (int): Number of warmup steps
            total_steps (int): Total number of training steps
            min_lr (float): Minimum learning rate
            last_epoch (int): The index of the last epoch
        """
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        super(CosineWarmupScheduler, self).__init__(optimizer, last_epoch)
    
    def get_lr(self):
        """
        Calculate learning rate based on current step.
        
        Returns:
            list: Learning rates for each parameter group
        """
        if self.last_epoch < self.warmup_steps:
            # Linear warmup
            return [base_lr * (self.last_epoch / self.warmup_steps) for base_lr in self.base_lrs]
        else:
            # Cosine annealing
            progress = (self.last_epoch - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            progress = min(1.0, progress)
            cosine_factor = 0.5 * (1 + math.cos(math.pi * progress))
            return [self.min_lr + (base_lr - self.min_lr) * cosine_factor for base_lr in self.base_lrs]

class AdaptiveGANScheduler:
    """
    Adaptive learning rate scheduler for GAN training.
    
    This scheduler adjusts learning rates based on the relative performance
    of the generator and discriminator to maintain training balance.
    """
    
    def __init__(
        self,
        generator_optimizer,
        discriminator_optimizer,
        initial_gen_lr=5e-5,
        initial_disc_lr=1e-4,
        min_lr=1e-7,
        max_lr=1e-3,
        adjustment_factor=0.1,
        balance_threshold=0.3
    ):
        """
        Initialize the adaptive scheduler.
        
        Args:
            generator_optimizer: Generator optimizer
            discriminator_optimizer: Discriminator optimizer
            initial_gen_lr (float): Initial generator learning rate
            initial_disc_lr (float): Initial discriminator learning rate
            min_lr (float): Minimum learning rate
            max_lr (float): Maximum learning rate
            adjustment_factor (float): Factor for learning rate adjustments
            balance_threshold (float): Threshold for determining imbalance
        """
        self.generator_optimizer = generator_optimizer
        self.discriminator_optimizer = discriminator_optimizer
        self.initial_gen_lr = initial_gen_lr
        self.initial_disc_lr = initial_disc_lr
        self.min_lr = min_lr
        self.max_lr = max_lr
        self.adjustment_factor = adjustment_factor
        self.balance_threshold = balance_threshold
        
        # Initialize learning rates
        self.set_learning_rate(self.generator_optimizer, initial_gen_lr)
        self.set_learning_rate(self.discriminator_optimizer, initial_disc_lr)
        
        # Track loss history
        self.gen_loss_history = []
        self.disc_loss_history = []
        self.window_size = 10  # Number of steps to consider for adaptation
    
    def set_learning_rate(self, optimizer, lr):
        """
        Set learning rate for all parameter groups in an optimizer.
        
        Args:
            optimizer: PyTorch optimizer
            lr (float): Learning rate
        """
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
    
    def get_current_lr(self, optimizer):
        """
        Get current learning rate from optimizer.
        
        Args:
            optimizer: PyTorch optimizer
            
        Returns:
            float: Current learning rate
        """
        return optimizer.param_groups[0]['lr']
    
    def update(self, gen_loss, disc_loss):
        """
        Update learning rates based on recent losses.
        
        Args:
            gen_loss (float): Generator loss
            disc_loss (float): Discriminator loss
            
        Returns:
            tuple: (generator_lr, discriminator_lr)
        """
        # Add losses to history
        self.gen_loss_history.append(gen_loss)
        self.disc_loss_history.append(disc_loss)
        
        # Only adapt after collecting enough history
        if len(self.gen_loss_history) < self.window_size:
            return (self.get_current_lr(self.generator_optimizer),
                    self.get_current_lr(self.discriminator_optimizer))
        
        # Keep only recent history
        self.gen_loss_history = self.gen_loss_history[-self.window_size:]
        self.disc_loss_history = self.disc_loss_history[-self.window_size:]
        
        # Calculate average losses
        avg_gen_loss = sum(self.gen_loss_history) / len(self.gen_loss_history)
        avg_disc_loss = sum(self.disc_loss_history) / len(self.disc_loss_history)
        
        # Calculate relative performance
        if avg_gen_loss > 0 and avg_disc_loss > 0:
            ratio = avg_gen_loss / avg_disc_loss
            
            # Get current learning rates
            gen_lr = self.get_current_lr(self.generator_optimizer)
            disc_lr = self.get_current_lr(self.discriminator_optimizer)
            
            # Adjust learning rates if imbalanced
            if ratio > 1 + self.balance_threshold:
                # Generator is losing too much, decrease discriminator learning rate
                new_disc_lr = max(self.min_lr, disc_lr * (1 - self.adjustment_factor))
                self.set_learning_rate(self.discriminator_optimizer, new_disc_lr)
                
            elif ratio < 1 - self.balance_threshold:
                # Discriminator is losing too much, decrease generator learning rate
                new_gen_lr = max(self.min_lr, gen_lr * (1 - self.adjustment_factor))
                self.set_learning_rate(self.generator_optimizer, new_gen_lr)
            
            # If both are performing well, can slightly increase learning rates
            elif avg_gen_loss < 0.5 and avg_disc_loss < 0.5:
                new_gen_lr = min(self.max_lr, gen_lr * (1 + self.adjustment_factor * 0.5))
                new_disc_lr = min(self.max_lr, disc_lr * (1 + self.adjustment_factor * 0.5))
                self.set_learning_rate(self.generator_optimizer, new_gen_lr)
                self.set_learning_rate(self.discriminator_optimizer, new_disc_lr)
        
        return (self.get_current_lr(self.generator_optimizer),
                self.get_current_lr(self.discriminator_optimizer))
