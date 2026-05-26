class HallucinationClassifier:
    def __init__(self, weight_entropy=0.4, weight_consistency=0.4, weight_semantic=0.2):
        self.weight_entropy = weight_entropy
        self.weight_consistency = weight_consistency
        self.weight_semantic = weight_semantic
        
    def classify(self, entropy_score: float, consistency_score: float, semantic_variance: float):
        """
        Calculates the weighted Risk Score and categorizes the risk level.
        Returns a tuple: (risk_score, risk_level)
        """
        risk_score = (
            (self.weight_entropy * entropy_score) +
            (self.weight_consistency * consistency_score) +
            (self.weight_semantic * semantic_variance)
        )
        
        # Ensure it's bounded between 0 and 1
        risk_score = max(0.0, min(1.0, risk_score))
        
        if risk_score < 0.35:
            risk_level = "LOW"
        elif risk_score <= 0.65:
            risk_level = "MEDIUM"
        else:
            risk_level = "HIGH"
            
        return risk_score, risk_level
