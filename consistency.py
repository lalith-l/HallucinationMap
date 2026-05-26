import itertools
from sentence_transformers import SentenceTransformer, util

# Load model globally to avoid reloading
_embedder = None

def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer('all-MiniLM-L6-v2')
    return _embedder

def calculate_lexical_consistency(main_answer: str, sampled_answers: list[str]) -> float:
    """
    Calculates lexical consistency (0 to 1).
    Higher score = higher uncertainty.
    We compute the Jaccard distance (1 - Jaccard similarity) between the main answer 
    and each sampled answer, then average it.
    """
    if not sampled_answers:
        return 0.0
        
    def jaccard_similarity(s1, s2):
        set1 = set(s1.lower().split())
        set2 = set(s2.lower().split())
        if not set1 and not set2:
            return 1.0
        if not set1 or not set2:
            return 0.0
        intersection = set1.intersection(set2)
        union = set1.union(set2)
        return len(intersection) / len(union)

    distances = []
    for sample in sampled_answers:
        sim = jaccard_similarity(main_answer, sample)
        distances.append(1.0 - sim) # Distance = 1 - sim
        
    return sum(distances) / len(distances)

def calculate_semantic_variance(main_answer: str, sampled_answers: list[str]) -> float:
    """
    Calculates semantic variance (0 to 1) using sentence embeddings.
    Higher score = higher uncertainty (answers are semantically different).
    """
    if not sampled_answers:
        return 0.0
        
    embedder = get_embedder()
    
    # Embed all answers
    all_answers = [main_answer] + sampled_answers
    embeddings = embedder.encode(all_answers, convert_to_tensor=True)
    
    # Calculate pairwise cosine similarities
    similarities = util.cos_sim(embeddings, embeddings)
    
    # Extract similarities between main answer (index 0) and sampled answers
    # Or average pairwise of all. Let's do average of all distinct pairs.
    n = len(all_answers)
    if n <= 1:
        return 0.0
        
    total_sim = 0.0
    count = 0
    for i, j in itertools.combinations(range(n), 2):
        total_sim += similarities[i][j].item()
        count += 1
        
    avg_sim = total_sim / count
    
    # Variance = 1 - similarity. Constrain to 0-1.
    variance = 1.0 - avg_sim
    return max(0.0, min(1.0, variance))
