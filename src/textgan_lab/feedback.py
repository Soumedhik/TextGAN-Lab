"""
Enhanced Feedback Mechanism for GAN Text Generation

This module implements an improved feedback mechanism between the discriminator and generator,
allowing for more effective training of text generation GANs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class EnhancedFeedbackMechanism:
    """
    Enhanced feedback mechanism for GAN text generation.
    
    This class implements multiple techniques to improve the feedback from the
    discriminator to the generator, addressing the key challenge in text GANs.
    """
    
    def __init__(
        self,
        temperature=0.8,
        quality_diversity_alpha=0.5,
        use_straight_through=True,
        use_multiple_embeddings=True,
        gradient_scaling=1.0
    ):
        """
        Initialize the enhanced feedback mechanism.
        
        Args:
            temperature (float): Temperature for Gumbel-Softmax
            quality_diversity_alpha (float): Trade-off parameter between quality and diversity
                                            (0 = focus on quality, 1 = focus on diversity)
            use_straight_through (bool): Whether to use straight-through estimator
            use_multiple_embeddings (bool): Whether to use multiple embedded representations
            gradient_scaling (float): Scaling factor for gradients
        """
        self.temperature = temperature
        self.quality_diversity_alpha = quality_diversity_alpha
        self.use_straight_through = use_straight_through
        self.use_multiple_embeddings = use_multiple_embeddings
        self.gradient_scaling = gradient_scaling
    
    def gumbel_softmax_sample(self, logits, temperature=1.0):
        """
        Sample from the Gumbel-Softmax distribution.
        
        Args:
            logits (torch.Tensor): Unnormalized log probabilities
            temperature (float): Temperature parameter
            
        Returns:
            torch.Tensor: Samples from the Gumbel-Softmax distribution
        """
        # Sample from Gumbel(0, 1)
        gumbel_noise = -torch.log(-torch.log(torch.rand_like(logits) + 1e-10) + 1e-10)
        
        # Add noise to logits
        gumbel_logits = (logits + gumbel_noise) / temperature
        
        # Apply softmax
        return F.softmax(gumbel_logits, dim=-1)
    
    def straight_through_gumbel_softmax(self, logits, temperature=1.0):
        """
        Straight-through Gumbel-Softmax for discrete sampling with gradient propagation.
        
        Args:
            logits (torch.Tensor): Unnormalized log probabilities
            temperature (float): Temperature parameter
            
        Returns:
            torch.Tensor: One-hot samples with straight-through gradient estimation
        """
        # Get soft samples
        soft_samples = self.gumbel_softmax_sample(logits, temperature)
        
        # Create hard samples (one-hot) using argmax
        indices = torch.argmax(soft_samples, dim=-1)
        hard_samples = F.one_hot(indices, num_classes=soft_samples.size(-1)).float()
        
        # Straight-through trick: use hard samples in forward pass but soft samples for gradient
        samples = hard_samples - soft_samples.detach() + soft_samples
        
        return samples
    
    def create_soft_embeddings(self, gumbel_output, embedding_matrix):
        """
        Create soft embeddings from Gumbel-Softmax output.
        
        Args:
            gumbel_output (torch.Tensor): Output from Gumbel-Softmax
            embedding_matrix (torch.Tensor): Embedding matrix
            
        Returns:
            torch.Tensor: Soft embeddings
        """
        # Reshape for batch matrix multiplication
        batch_size, seq_len, vocab_size = gumbel_output.size()
        gumbel_output_flat = gumbel_output.view(-1, vocab_size)  # [batch_size*seq_len, vocab_size]
        
        # Multiply with embedding matrix
        soft_embeddings = torch.matmul(gumbel_output_flat, embedding_matrix)  # [batch_size*seq_len, embedding_dim]
        soft_embeddings = soft_embeddings.view(batch_size, seq_len, -1)  # [batch_size, seq_len, embedding_dim]
        
        return soft_embeddings
    
    def create_multiple_embeddings(self, gumbel_output, embedding_matrix, num_samples=5):
        """
        Create multiple embedded representations for more robust feedback.
        
        Args:
            gumbel_output (torch.Tensor): Output from Gumbel-Softmax
            embedding_matrix (torch.Tensor): Embedding matrix
            num_samples (int): Number of samples to generate
            
        Returns:
            list: List of soft embeddings
        """
        embeddings_list = []
        
        for _ in range(num_samples):
            # Sample from Gumbel-Softmax with different noise
            sample = self.gumbel_softmax_sample(
                torch.log(gumbel_output + 1e-10),  # Convert to log probabilities
                temperature=self.temperature
            )
            
            # Create soft embeddings
            embeddings = self.create_soft_embeddings(sample, embedding_matrix)
            embeddings_list.append(embeddings)
        
        return embeddings_list
    
    def get_discriminator_feedback(
        self,
        logits,
        embedding_matrix,
        discriminator_forward_fn,
        attention_mask=None
    ):
        """
        Get feedback from discriminator using differentiable sampling.
        
        Args:
            logits (torch.Tensor): Logits from generator
            embedding_matrix (torch.Tensor): Embedding matrix
            discriminator_forward_fn (callable): Function to forward pass through discriminator
            attention_mask (torch.Tensor, optional): Attention mask
            
        Returns:
            tuple: (human_score, soft_embeddings)
        """
        # Use Gumbel-Softmax to get differentiable "soft" tokens
        if self.use_straight_through:
            gumbel_output = self.straight_through_gumbel_softmax(logits, self.temperature)
        else:
            gumbel_output = self.gumbel_softmax_sample(logits, self.temperature)
        
        # Create soft embeddings
        soft_embeddings = self.create_soft_embeddings(gumbel_output, embedding_matrix)
        
        # If using multiple embeddings, get feedback on multiple samples
        if self.use_multiple_embeddings:
            embeddings_list = self.create_multiple_embeddings(gumbel_output, embedding_matrix)
            
            # Get human-ness scores for each embedding
            human_scores = []
            for emb in embeddings_list:
                score = discriminator_forward_fn(emb, attention_mask)
                human_scores.append(score)
            
            # Average the scores
            human_score = torch.mean(torch.stack(human_scores), dim=0)
        else:
            # Get human-ness score from the discriminator
            human_score = discriminator_forward_fn(soft_embeddings, attention_mask)
        
        return human_score, soft_embeddings
    
    def calculate_generator_loss(
        self,
        lm_loss,
        human_score,
        diversity_penalty=None
    ):
        """
        Calculate enhanced generator loss with quality-diversity trade-off.
        
        Args:
            lm_loss (torch.Tensor): Language modeling loss
            human_score (torch.Tensor): Human-ness score from discriminator
            diversity_penalty (torch.Tensor, optional): Penalty for lack of diversity
            
        Returns:
            tuple: (combined_loss, lm_loss_item, human_loss_item, diversity_loss_item)
        """
        # Convert human_score to a loss (we want to maximize human_score, so we minimize -human_score)
        human_loss = -torch.mean(human_score)
        
        # Scale gradients if needed
        if self.gradient_scaling != 1.0:
            human_loss = human_loss * self.gradient_scaling
        
        # If diversity penalty is provided, incorporate it
        if diversity_penalty is not None:
            # Combine the losses with quality-diversity trade-off
            # alpha controls the trade-off between quality (human-ness) and diversity
            quality_loss = (1 - self.quality_diversity_alpha) * lm_loss + self.quality_diversity_alpha * human_loss
            diversity_loss = diversity_penalty
            combined_loss = quality_loss + diversity_loss
            
            return combined_loss, lm_loss.item(), human_loss.item(), diversity_loss.item()
        else:
            # Combine the losses without diversity penalty
            combined_loss = (1 - self.quality_diversity_alpha) * lm_loss + self.quality_diversity_alpha * human_loss
            
            return combined_loss, lm_loss.item(), human_loss.item(), 0.0
    
    def calculate_diversity_penalty(self, generated_texts, tokenizer, device):
        """
        Calculate diversity penalty based on n-gram repetition.
        
        Args:
            generated_texts (list): List of generated text token IDs
            tokenizer: Tokenizer for decoding
            device (torch.device): Device to run the computation on
            
        Returns:
            torch.Tensor: Diversity penalty
        """
        batch_size = len(generated_texts)
        penalties = []
        
        for text_ids in generated_texts:
            # Decode to text
            text = tokenizer.decode(text_ids, skip_special_tokens=True)
            
            # Tokenize to words
            words = text.split()
            
            # Skip if too short
            if len(words) < 4:
                penalties.append(0.0)
                continue
            
            # Count 3-gram and 4-gram repetitions
            ngram_counts = {}
            repetition_count = 0
            
            for n in [3, 4]:
                if len(words) >= n:
                    for i in range(len(words) - n + 1):
                        ngram = tuple(words[i:i+n])
                        ngram_counts[ngram] = ngram_counts.get(ngram, 0) + 1
                        if ngram_counts[ngram] > 1:
                            repetition_count += 1
            
            # Calculate penalty (normalized by text length)
            penalty = repetition_count / max(1, len(words) - 2)
            penalties.append(penalty)
        
        # Convert to tensor
        penalty_tensor = torch.tensor(penalties, device=device).mean()
        
        return penalty_tensor
