"""
Self-BLEU Implementation for Evaluating Text Diversity

This module provides functions for calculating Self-BLEU scores,
which measure the diversity of generated text samples.
"""

import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import numpy as np
from tqdm import tqdm

def calculate_self_bleu(generated_texts, n_gram=4, sample_size=None):
    """
    Calculate Self-BLEU score for a set of generated texts.
    
    Self-BLEU measures diversity by treating each text as a hypothesis and
    all other texts as references. Lower Self-BLEU indicates higher diversity.
    
    Args:
        generated_texts (list): List of generated text samples
        n_gram (int): Maximum n-gram to consider (1 to n_gram)
        sample_size (int, optional): Number of samples to use. If None, use all.
        
    Returns:
        dict: Dictionary of Self-BLEU scores for different n-grams
    """
    if not generated_texts:
        return {f"self_bleu_{i}": 0.0 for i in range(1, n_gram + 1)}
    
    # Ensure NLTK punkt is downloaded
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt')
    
    # Tokenize all texts
    tokenized_texts = [nltk.word_tokenize(text.lower()) for text in generated_texts]
    
    # If sample_size is provided and smaller than the number of texts, sample randomly
    if sample_size and sample_size < len(tokenized_texts):
        indices = np.random.choice(len(tokenized_texts), sample_size, replace=False)
        tokenized_texts = [tokenized_texts[i] for i in indices]
    
    # Initialize smoothing function
    smoothie = SmoothingFunction().method1
    
    # Calculate Self-BLEU for different n-grams
    self_bleu_scores = {f"self_bleu_{i}": 0.0 for i in range(1, n_gram + 1)}
    
    # For each text, calculate BLEU against all other texts
    for i, hypothesis in enumerate(tqdm(tokenized_texts, desc="Calculating Self-BLEU")):
        # Use all other texts as references
        references = [tokenized_texts[j] for j in range(len(tokenized_texts)) if j != i]
        
        # If there are no references (only one text), skip
        if not references:
            continue
        
        # Calculate BLEU for different n-grams
        for n in range(1, n_gram + 1):
            weights = tuple([1.0 / n] * n + [0.0] * (4 - n))  # Adjust weights for n-gram
            score = sentence_bleu(references, hypothesis, weights=weights, smoothing_function=smoothie)
            self_bleu_scores[f"self_bleu_{n}"] += score
    
    # Average the scores
    for key in self_bleu_scores:
        self_bleu_scores[key] /= len(tokenized_texts)
    
    return self_bleu_scores
