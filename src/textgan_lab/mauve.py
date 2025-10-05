"""
MAUVE Score Implementation for Text Generation Evaluation

This module provides functions for calculating MAUVE scores,
which measure the divergence between distributions of human and machine-generated text.
MAUVE has been shown to have high correlation with human judgments of text quality.
"""

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity
from scipy.linalg import sqrtm

class MAUVEScorer:
    """
    A class to calculate MAUVE scores for evaluating text generation quality.
    
    MAUVE (Measuring the Gap Between Neural Text and Human Text) measures the
    divergence between the distribution of human-written and machine-generated text.
    
    This is a simplified implementation that uses BERT embeddings and
    the Jensen-Shannon divergence between the distributions.
    """
    
    def __init__(self, model_name="bert-base-uncased", device=None):
        """
        Initialize the MAUVE scorer.
        
        Args:
            model_name (str): Name of the pretrained model to use for embeddings
            device (torch.device): Device to run the model on
        """
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
            
        self.model.to(self.device)
        self.model.eval()
    
    def get_embeddings(self, texts):
        """
        Get embeddings for a list of texts.
        
        Args:
            texts (list): List of text strings
            
        Returns:
            numpy.ndarray: Array of embeddings
        """
        embeddings = []
        
        with torch.no_grad():
            for text in texts:
                # Tokenize and prepare input
                inputs = self.tokenizer(text, return_tensors="pt", 
                                        padding=True, truncation=True, 
                                        max_length=512).to(self.device)
                
                # Get model output
                outputs = self.model(**inputs)
                
                # Use CLS token embedding as text representation
                embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                embeddings.append(embedding[0])
        
        return np.array(embeddings)
    
    def calculate_js_divergence(self, p_embeddings, q_embeddings):
        """
        Calculate Jensen-Shannon divergence between two distributions.
        
        Args:
            p_embeddings (numpy.ndarray): Embeddings of the first distribution
            q_embeddings (numpy.ndarray): Embeddings of the second distribution
            
        Returns:
            float: Jensen-Shannon divergence
        """
        # Calculate mean embeddings
        p_mean = np.mean(p_embeddings, axis=0)
        q_mean = np.mean(q_embeddings, axis=0)
        
        # Calculate covariance matrices
        p_cov = np.cov(p_embeddings, rowvar=False)
        q_cov = np.cov(q_embeddings, rowvar=False)
        
        # Calculate mean of covariance matrices
        m_cov = (p_cov + q_cov) / 2
        
        # Calculate KL divergence terms
        # Using the formula for KL divergence between multivariate Gaussians
        term1 = np.sum(np.square(q_mean - p_mean)) / 2
        
        # Calculate determinants safely
        p_cov_det = max(np.linalg.det(p_cov), 1e-10)
        q_cov_det = max(np.linalg.det(q_cov), 1e-10)
        m_cov_det = max(np.linalg.det(m_cov), 1e-10)
        
        term2 = 0.5 * (np.log(m_cov_det / p_cov_det) + np.log(m_cov_det / q_cov_det))
        
        # Calculate Jensen-Shannon divergence
        js_divergence = term1 + term2
        
        return js_divergence
    
    def calculate_mauve(self, human_texts, generated_texts, max_samples=None):
        """
        Calculate MAUVE score between human and generated texts.
        
        Args:
            human_texts (list): List of human-written texts
            generated_texts (list): List of machine-generated texts
            max_samples (int, optional): Maximum number of samples to use
            
        Returns:
            float: MAUVE score (1 - JS divergence)
        """
        # Limit the number of samples if specified
        if max_samples is not None:
            human_texts = human_texts[:max_samples]
            generated_texts = generated_texts[:max_samples]
        
        # Get embeddings
        human_embeddings = self.get_embeddings(human_texts)
        generated_embeddings = self.get_embeddings(generated_texts)
        
        # Calculate Jensen-Shannon divergence
        js_divergence = self.calculate_js_divergence(human_embeddings, generated_embeddings)
        
        # MAUVE score is 1 - JS divergence (higher is better)
        mauve_score = 1 - min(js_divergence, 1.0)
        
        return mauve_score
