from src.hallucination_map.llm_backend import get_llm_backend
from src.hallucination_map.uncertainty.entropy import calculate_entropy_score
from src.hallucination_map.uncertainty.consistency import calculate_lexical_consistency, calculate_semantic_variance
from src.hallucination_map.classifier import HallucinationClassifier

class HallucinationPipeline:
    def __init__(self, use_openai=False):
        self.llm = get_llm_backend(use_openai=use_openai)
        self.classifier = HallucinationClassifier()
        
    def evaluate_question(self, prompt: str, n_samples: int = 3, fast_mode: bool = False):
        """
        Runs the full pipeline on a given prompt.
        Returns a dictionary with all metrics and the final answer.
        """
        # 1. Generation
        main_answer, token_logprobs, sampled_answers = self.llm.generate_answers(
            prompt, n_samples=n_samples, fast_mode=fast_mode
        )
        
        # 2. Calculate Uncertainty Signals
        entropy_score = calculate_entropy_score(token_logprobs)
        
        if not fast_mode and len(sampled_answers) > 0:
            consistency_score = calculate_lexical_consistency(main_answer, sampled_answers)
            semantic_variance = calculate_semantic_variance(main_answer, sampled_answers)
        else:
            consistency_score = 0.0
            semantic_variance = 0.0
            
        # 3. Classify Risk
        risk_score, risk_level = self.classifier.classify(
            entropy_score, consistency_score, semantic_variance
        )
        
        return {
            "question": prompt,
            "main_answer": main_answer,
            "entropy_score": entropy_score,
            "consistency_score": consistency_score,
            "semantic_variance": semantic_variance,
            "risk_score": risk_score,
            "risk_level": risk_level,
            "sampled_answers": sampled_answers
        }
