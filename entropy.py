import math

def calculate_entropy_score(logprobs: list[float]) -> float:
    """
    Calculates an uncertainty score (0 to 1) based on token log probabilities.
    Higher score = higher uncertainty (hallucination risk).
    
    We convert logprobs to probabilities, average them, and invert.
    score = 1.0 - average_probability
    """
    if not logprobs:
        return 0.0
        
    probs = [math.exp(lp) for lp in logprobs]
    avg_prob = sum(probs) / len(probs)
    
    # Uncertainty is the complement of the average confidence
    uncertainty = 1.0 - avg_prob
    
    return max(0.0, min(1.0, uncertainty))
