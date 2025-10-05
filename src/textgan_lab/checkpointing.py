"""
Model Checkpointing Utilities for GAN Text Generation

This module provides functions for saving and loading model checkpoints,
tracking best models based on various metrics, and resuming training from checkpoints.
"""

import os
import json
import torch
import numpy as np
from datetime import datetime
from pathlib import Path


class ModelCheckpointer:
    """
    A class to handle model checkpointing for GAN text generation.
    
    Features:
    - Save model checkpoints at regular intervals
    - Track multiple evaluation metrics
    - Save best models based on different metrics
    - Resume training from checkpoints
    - Early stopping based on validation metrics
    """
    
    def __init__(
        self,
        checkpoint_dir="checkpoints",
        save_interval=1,
        max_to_keep=3,
        early_stopping_patience=5,
        early_stopping_metric="human_score",
        early_stopping_mode="max",
        verbose=True
    ):
        """
        Initialize the ModelCheckpointer.
        
        Args:
            checkpoint_dir (str): Directory to save checkpoints
            save_interval (int): Save checkpoints every N epochs
            max_to_keep (int): Maximum number of recent checkpoints to keep
            early_stopping_patience (int): Number of epochs with no improvement after which training will stop
            early_stopping_metric (str): Metric to monitor for early stopping
            early_stopping_mode (str): 'min' or 'max' - whether to minimize or maximize the monitored metric
            verbose (bool): Whether to print checkpoint information
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.save_interval = save_interval
        self.max_to_keep = max_to_keep
        self.early_stopping_patience = early_stopping_patience
        self.early_stopping_metric = early_stopping_metric
        self.early_stopping_mode = early_stopping_mode
        self.verbose = verbose
        
        # Create checkpoint directory if it doesn't exist
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        # Initialize tracking variables
        self.best_metrics = {}
        self.best_epoch = {}
        self.epochs_without_improvement = 0
        self.checkpoint_files = []
        self.training_history = {
            "generator_loss": [],
            "discriminator_loss": [],
            "lm_loss": [],
            "human_loss": [],
            "perplexity": [],
            "human_score": [],
            "bleu": [],
            "rouge1": [],
            "rouge2": [],
            "rougeL": [],
            "self_bleu": []
        }
        
        # Initialize best metrics based on early stopping mode
        if self.early_stopping_mode == "min":
            self.best_metrics[self.early_stopping_metric] = float('inf')
        else:
            self.best_metrics[self.early_stopping_metric] = float('-inf')
    
    def save_checkpoint(
        self,
        epoch,
        generator,
        discriminator,
        generator_optimizer,
        discriminator_optimizer,
        generator_scheduler,
        discriminator_scheduler,
        metrics,
        is_best=False
    ):
        """
        Save a checkpoint of the models, optimizers, schedulers, and metrics.
        
        Args:
            epoch (int): Current epoch number
            generator (nn.Module): Generator model
            discriminator (nn.Module): Discriminator model
            generator_optimizer (Optimizer): Generator optimizer
            discriminator_optimizer (Optimizer): Discriminator optimizer
            generator_scheduler (LRScheduler): Generator learning rate scheduler
            discriminator_scheduler (LRScheduler): Discriminator learning rate scheduler
            metrics (dict): Dictionary of evaluation metrics
            is_best (bool): Whether this checkpoint has the best performance so far
        """
        # Only save at specified intervals or if it's the best model
        if (epoch % self.save_interval != 0) and not is_best:
            return
        
        # Create checkpoint filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        checkpoint_name = f"checkpoint_epoch_{epoch}_{timestamp}"
        if is_best:
            checkpoint_name += f"_best_{self.early_stopping_metric}"
        
        checkpoint_path = self.checkpoint_dir / f"{checkpoint_name}.pt"
        
        # Create checkpoint dictionary
        checkpoint = {
            'epoch': epoch,
            'generator_state_dict': generator.state_dict(),
            'discriminator_state_dict': discriminator.state_dict(),
            'generator_optimizer': generator_optimizer.state_dict(),
            'discriminator_optimizer': discriminator_optimizer.state_dict(),
            'generator_scheduler': generator_scheduler.state_dict() if generator_scheduler else None,
            'discriminator_scheduler': discriminator_scheduler.state_dict() if discriminator_scheduler else None,
            'metrics': metrics
        }
        
        # Save the checkpoint
        torch.save(checkpoint, checkpoint_path)
        
        # Add to list of checkpoint files
        self.checkpoint_files.append(checkpoint_path)
        
        # Remove old checkpoints if exceeding max_to_keep
        if len(self.checkpoint_files) > self.max_to_keep:
            oldest_checkpoint = self.checkpoint_files.pop(0)
            if os.path.exists(oldest_checkpoint) and not "best" in str(oldest_checkpoint):
                os.remove(oldest_checkpoint)
        
        if self.verbose:
            print(f"Checkpoint saved: {checkpoint_path}")
    
    def load_checkpoint(
        self,
        generator,
        discriminator,
        generator_optimizer=None,
        discriminator_optimizer=None,
        generator_scheduler=None,
        discriminator_scheduler=None,
        checkpoint_path=None,
        device=None
    ):
        """
        Load a checkpoint.
        
        Args:
            generator (nn.Module): Generator model
            discriminator (nn.Module): Discriminator model
            generator_optimizer (Optimizer, optional): Generator optimizer
            discriminator_optimizer (Optimizer, optional): Discriminator optimizer
            generator_scheduler (LRScheduler, optional): Generator learning rate scheduler
            discriminator_scheduler (LRScheduler, optional): Discriminator learning rate scheduler
            checkpoint_path (str, optional): Path to specific checkpoint to load. If None, loads the best checkpoint.
            device (torch.device, optional): Device to load the models to
            
        Returns:
            int: The epoch number of the loaded checkpoint
            dict: The metrics from the loaded checkpoint
        """
        if checkpoint_path is None:
            # Find the best checkpoint
            best_checkpoints = list(self.checkpoint_dir.glob(f"*best_{self.early_stopping_metric}*.pt"))
            if not best_checkpoints:
                # If no best checkpoint exists, find the latest checkpoint
                checkpoints = list(self.checkpoint_dir.glob("checkpoint_epoch_*.pt"))
                if not checkpoints:
                    if self.verbose:
                        print("No checkpoints found.")
                    return 0, {}
                checkpoint_path = max(checkpoints, key=os.path.getctime)
            else:
                checkpoint_path = max(best_checkpoints, key=os.path.getctime)
        
        if not os.path.exists(checkpoint_path):
            if self.verbose:
                print(f"Checkpoint {checkpoint_path} not found.")
            return 0, {}
        
        # Load the checkpoint
        if device is not None:
            checkpoint = torch.load(checkpoint_path, map_location=device)
        else:
            checkpoint = torch.load(checkpoint_path)
        
        # Load model states
        generator.load_state_dict(checkpoint['generator_state_dict'])
        discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
        
        # Load optimizer states if provided
        if generator_optimizer is not None and 'generator_optimizer' in checkpoint:
            generator_optimizer.load_state_dict(checkpoint['generator_optimizer'])
        
        if discriminator_optimizer is not None and 'discriminator_optimizer' in checkpoint:
            discriminator_optimizer.load_state_dict(checkpoint['discriminator_optimizer'])
        
        # Load scheduler states if provided
        if generator_scheduler is not None and 'generator_scheduler' in checkpoint and checkpoint['generator_scheduler'] is not None:
            generator_scheduler.load_state_dict(checkpoint['generator_scheduler'])
        
        if discriminator_scheduler is not None and 'discriminator_scheduler' in checkpoint and checkpoint['discriminator_scheduler'] is not None:
            discriminator_scheduler.load_state_dict(checkpoint['discriminator_scheduler'])
        
        if self.verbose:
            print(f"Checkpoint loaded: {checkpoint_path}")
        
        return checkpoint['epoch'], checkpoint['metrics']
    
    def update_metrics(self, epoch, metrics):
        """
        Update the training history and check for best metrics.
        
        Args:
            epoch (int): Current epoch number
            metrics (dict): Dictionary of evaluation metrics
            
        Returns:
            bool: Whether early stopping should be triggered
            bool: Whether this checkpoint has the best performance so far
        """
        # Update training history
        for key, value in metrics.items():
            if key in self.training_history:
                self.training_history[key].append(value)
        
        # Check if this is the best model according to the early stopping metric
        is_best = False
        if self.early_stopping_metric in metrics:
            current_metric = metrics[self.early_stopping_metric]
            
            if self.early_stopping_mode == "min":
                is_improvement = current_metric < self.best_metrics.get(self.early_stopping_metric, float('inf'))
            else:
                is_improvement = current_metric > self.best_metrics.get(self.early_stopping_metric, float('-inf'))
            
            if is_improvement:
                self.best_metrics[self.early_stopping_metric] = current_metric
                self.best_epoch[self.early_stopping_metric] = epoch
                self.epochs_without_improvement = 0
                is_best = True
                
                if self.verbose:
                    print(f"New best {self.early_stopping_metric}: {current_metric:.4f}")
            else:
                self.epochs_without_improvement += 1
                
                if self.verbose:
                    print(f"No improvement in {self.early_stopping_metric} for {self.epochs_without_improvement} epochs.")
        
        # Check for early stopping
        should_stop = self.epochs_without_improvement >= self.early_stopping_patience
        if should_stop and self.verbose:
            print(f"Early stopping triggered after {self.epochs_without_improvement} epochs without improvement.")
        
        return should_stop, is_best
    
    def save_training_history(self):
        """
        Save the training history to a JSON file.
        """
        history_path = self.checkpoint_dir / "training_history.json"
        
        # Convert numpy values to Python native types for JSON serialization
        serializable_history = {}
        for key, values in self.training_history.items():
            serializable_history[key] = [float(v) if isinstance(v, (np.number, float)) else v for v in values]
        
        with open(history_path, 'w') as f:
            json.dump(serializable_history, f, indent=2)
        
        if self.verbose:
            print(f"Training history saved to {history_path}")
    
    def load_training_history(self):
        """
        Load the training history from a JSON file.
        
        Returns:
            dict: The loaded training history
        """
        history_path = self.checkpoint_dir / "training_history.json"
        
        if not os.path.exists(history_path):
            if self.verbose:
                print(f"Training history file {history_path} not found.")
            return self.training_history
        
        with open(history_path, 'r') as f:
            self.training_history = json.load(f)
        
        if self.verbose:
            print(f"Training history loaded from {history_path}")
        
        return self.training_history
