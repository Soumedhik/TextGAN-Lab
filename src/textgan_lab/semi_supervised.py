"""
Semi-Supervised Training Approach for GAN Text Generation

This module implements a semi-supervised training approach that combines
real data with GAN-generated samples for improved text generation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import numpy as np
from tqdm import tqdm

class SemiSupervisedTrainer:
    """
    Semi-supervised training approach for GAN text generation.
    
    This class implements a training strategy that alternates between
    standard GAN training and fine-tuning the generator with a mix
    of real and generated data.
    """
    
    def __init__(
        self,
        generator,
        discriminator,
        tokenizer,
        real_data_loader,
        generator_optimizer,
        discriminator_optimizer,
        device,
        mixing_ratio=0.3,
        semi_supervised_interval=2
    ):
        """
        Initialize the semi-supervised trainer.
        
        Args:
            generator: Generator model
            discriminator: Discriminator model
            tokenizer: Tokenizer for text processing
            real_data_loader: DataLoader for real text data
            generator_optimizer: Optimizer for the generator
            discriminator_optimizer: Optimizer for the discriminator
            device: Device to run the models on
            mixing_ratio (float): Ratio of generated samples to mix with real data
            semi_supervised_interval (int): Number of standard GAN epochs before
                                           one semi-supervised epoch
        """
        self.generator = generator
        self.discriminator = discriminator
        self.tokenizer = tokenizer
        self.real_data_loader = real_data_loader
        self.generator_optimizer = generator_optimizer
        self.discriminator_optimizer = discriminator_optimizer
        self.device = device
        self.mixing_ratio = mixing_ratio
        self.semi_supervised_interval = semi_supervised_interval
        
        # Loss function for semi-supervised training
        self.criterion = nn.CrossEntropyLoss()
    
    def generate_samples_for_mixing(self, batch_size, max_length):
        """
        Generate text samples for mixing with real data.
        
        Args:
            batch_size (int): Number of samples to generate
            max_length (int): Maximum sequence length
            
        Returns:
            torch.Tensor: Generated token IDs
        """
        self.generator.eval()
        
        # Generate random prompts (single tokens)
        prompt_ids = torch.randint(
            100, 1000,  # Random token IDs from common vocabulary range
            (batch_size, 1),
            device=self.device
        )
        
        with torch.no_grad():
            # Generate text
            generated_ids = self.generator.generate(
                prompt_ids,
                max_length=max_length,
                do_sample=True,
                top_k=50,
                top_p=0.95,
                temperature=0.8,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        return generated_ids
    
    def mix_real_and_generated(self, real_batch, generated_ids):
        """
        Mix real and generated samples for semi-supervised training.
        
        Args:
            real_batch (dict): Batch of real data
            generated_ids (torch.Tensor): Generated token IDs
            
        Returns:
            tuple: (mixed_input_ids, mixed_attention_mask, mixed_labels)
        """
        batch_size = real_batch["input_ids"].size(0)
        num_generated = int(batch_size * self.mixing_ratio)
        
        # Select subset of real samples
        real_subset_indices = random.sample(range(batch_size), batch_size - num_generated)
        real_input_ids = real_batch["input_ids"][real_subset_indices]
        real_attention_mask = real_batch["attention_mask"][real_subset_indices]
        
        # Select subset of generated samples
        generated_subset = generated_ids[:num_generated]
        
        # Create attention masks for generated samples
        generated_attention_mask = (generated_subset != self.tokenizer.pad_token_id).long()
        
        # Concatenate real and generated samples
        mixed_input_ids = torch.cat([real_input_ids, generated_subset], dim=0)
        mixed_attention_mask = torch.cat([real_attention_mask, generated_attention_mask], dim=0)
        
        # Create labels (same as input_ids for language modeling)
        mixed_labels = mixed_input_ids.clone()
        
        # Shuffle the mixed data
        indices = torch.randperm(mixed_input_ids.size(0))
        mixed_input_ids = mixed_input_ids[indices]
        mixed_attention_mask = mixed_attention_mask[indices]
        mixed_labels = mixed_labels[indices]
        
        return mixed_input_ids, mixed_attention_mask, mixed_labels
    
    def semi_supervised_epoch(self, epoch, max_length):
        """
        Run one epoch of semi-supervised training.
        
        Args:
            epoch (int): Current epoch number
            max_length (int): Maximum sequence length
            
        Returns:
            float: Average loss for the epoch
        """
        self.generator.train()
        total_loss = 0
        num_batches = 0
        
        progress_bar = tqdm(self.real_data_loader, desc=f"Semi-supervised Epoch {epoch}")
        for batch in progress_bar:
            batch = {k: v.to(self.device) for k, v in batch.items()}
            batch_size = batch["input_ids"].size(0)
            
            # Generate samples
            generated_ids = self.generate_samples_for_mixing(batch_size, max_length)
            
            # Mix real and generated samples
            mixed_input_ids, mixed_attention_mask, mixed_labels = self.mix_real_and_generated(
                batch, generated_ids
            )
            
            # Train generator on mixed data
            self.generator_optimizer.zero_grad()
            outputs = self.generator(
                input_ids=mixed_input_ids,
                attention_mask=mixed_attention_mask,
                labels=mixed_labels
            )
            loss = outputs.loss
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.generator.parameters(), max_norm=1.0)
            
            self.generator_optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            progress_bar.set_postfix({"loss": loss.item()})
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def should_run_semi_supervised(self, epoch):
        """
        Determine if the current epoch should use semi-supervised training.
        
        Args:
            epoch (int): Current epoch number
            
        Returns:
            bool: Whether to run semi-supervised training
        """
        return epoch > 0 and epoch % self.semi_supervised_interval == 0
