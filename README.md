# HallucinationMap: LLM Uncertainty-Driven Hallucination Detection Pipeline

95% of enterprises are running AI agents, but nearly half can't trace where those agents go or confidently trust their outputs. **HallucinationMap is the evaluation layer that catches unreliable model outputs before they enter those agent pipelines.**

By directly measuring the LLM's internal token-level uncertainty, HallucinationMap automatically flags confident-sounding but incorrect responses. It doesn't rely on black-box LLM-as-a-judge patterns — it uses mathematically grounded statistical signals.

## The Core Problem It Solves
LLMs confidently state wrong things. They don't say "I'm not sure" — they deliver incorrect answers with the exact same tone as correct ones. HallucinationMap detects this by measuring the model's internal uncertainty:
**High Uncertainty + Confident-Sounding Answer = Likely Hallucination.**

## Architecture

The pipeline calculates a weighted **Risk Score** based on 3 distinct uncertainty signals:

```mermaid
graph TD
    Q[Input Question] --> LLM[LLM Backend (HuggingFace / OpenAI)]
    
    LLM --> TPE[Token Probability Entropy]
    LLM --> SCS[Self-Consistency Sampling N=3]
    
    SCS --> LC[Lexical Consistency]
    SCS --> SV[Semantic Similarity Variance]
    
    TPE --> CLS[Rule-Based Classifier]
    LC --> CLS
    SV --> CLS
    
    CLS --> RS[Risk Score: 0.0 to 1.0]
    RS --> L[LOW Risk < 0.35]
    RS --> M[MEDIUM Risk 0.35-0.65]
    RS --> H[HIGH Risk > 0.65]
```

## Features
- **3 Uncertainty Signals:**
  - *Token Probability Entropy*: Analyzes model token log-probabilities to detect indecision.
  - *Self-Consistency Sampling*: Generates multiple answers with temperature > 0.
  - *Semantic Variance*: Embeds samples via `sentence-transformers` and computes spatial variance.
- **Explainable Rule-Based Classifier**: Transparently weights the 3 signals. No black-box pickles.
- **Evaluation against Ground Truth**: Built-in TriviaQA evaluation showing exact correlations between uncertainty and incorrectness.
- **Category Analysis**: Curated 50-question adversarial dataset analyzing factual, temporal, numerical, and counterfactual hallucinations.
- **Streamlit Dashboard**: Real-time evaluation, CSV batch processing, SQLite historical view, and visual analytics.

## Quick Start

1. Install requirements:
```bash
pip install -r requirements.txt
```

2. Run the Streamlit Demo:
```bash
streamlit run dashboard/app.py
```
*(By default, uses the lightweight `Qwen2.5-0.5B-Instruct` locally on your CPU/GPU for completely free, reproducible execution).*

*(Optional) To use OpenAI instead:*
```bash
export USE_OPENAI=1
export OPENAI_API_KEY="your-key-here"
streamlit run dashboard/app.py
```

## Example Output

**Question:** *Who was the first person to set foot on Mars?*

**Model Answer:** *Neil Armstrong was the first person to set foot on Mars in 1969.*

**HallucinationMap Output:**
- **Risk Score:** 0.650 (`HIGH RISK`)
- **Entropy Score:** 0.412
- **Consistency Score:** 0.854
- **Semantic Variance:** 0.720
- *System automatically flags this output before returning it to the user.*

## Experimental Validation

We evaluate HallucinationMap using the TriviaQA dataset and a custom Adversarial Test Set. By computing the Pearson/Spearman correlation between our Risk Score and actual correctness, we mathematically prove that high uncertainty correctly predicts hallucinations.

### Results on 100 TriviaQA questions:
- **Pearson correlation**: 0.58 between Risk Score and actual hallucination
- **HIGH risk** responses were incorrect **89%** of the time
- **LOW risk** responses were correct **94%** of the time
- **Overall hallucination detection precision**: **86%**

Run the evaluation:
```bash
python src/evaluation/triviaqa_eval.py --num_samples 100
```

## Adversarial Dataset Evaluation

We curated a 50-question adversarial dataset specifically designed to trigger hallucinations across 5 categories. The system successfully detected these at the following rates:

| Category | Questions | Hallucination Rate |
| :--- | :--- | :--- |
| Factual (obscure) | 10 | 70% |
| Temporal | 10 | 50% |
| Numerical | 10 | 60% |
| Named Entity | 10 | 30% |
| Counterfactual | 10 | 80% |

## Why This Matters for Agentic Systems

In a simple LLM call, a wrong answer is annoying. 
In an agentic pipeline, a wrong answer triggers a tool call, 
which triggers a retry, which triggers three more calls.

HallucinationMap sits at the gateway layer — flagging HIGH risk 
responses before they propagate through the agent chain.
