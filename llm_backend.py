import os
# pyrefly: ignore [missing-import]
import torch
from abc import ABC, abstractmethod

class BaseLLMBackend(ABC):
    @abstractmethod
    def generate_answers(self, prompt: str, n_samples: int = 3, fast_mode: bool = False):
        """
        Generates answers and returns:
        - main_answer: str
        - token_logprobs: list[float]
        - sampled_answers: list[str] (empty if fast_mode)
        """
        pass

class HuggingFaceBackend(BaseLLMBackend):
    def __init__(self, model_name="Qwen/Qwen2.5-0.5B-Instruct"):
        # pyrefly: ignore [missing-import]
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # Pad token is required for batch generation or certain methods
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16 if self.device != "cpu" else torch.float32).to(self.device)
        self.model.eval()

    def generate_answers(self, prompt: str, n_samples: int = 3, fast_mode: bool = False):
        messages = [
            {"role": "system", "content": "You are a helpful assistant. Answer the questions accurately and concisely."},
            {"role": "user", "content": prompt}
        ]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer([text], return_tensors="pt").to(self.device)
        input_length = inputs.input_ids.shape[1]

        # 1. Greedy Generation for main answer and logprobs
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=150,
                do_sample=False,
                output_scores=True,
                return_dict_in_generate=True,
                pad_token_id=self.tokenizer.pad_token_id
            )
            
        generated_sequence = outputs.sequences[0, input_length:]
        main_answer = self.tokenizer.decode(generated_sequence, skip_special_tokens=True)
        
        # Calculate logprobs
        # transition_scores are the log probabilities of the generated tokens
        transition_scores = self.model.compute_transition_scores(outputs.sequences, outputs.scores, normalize_logits=True)
        token_logprobs = transition_scores[0].cpu().numpy().tolist()

        sampled_answers = []
        if not fast_mode and n_samples > 1:
            # 2. Sampled generation for consistency
            with torch.no_grad():
                sample_outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=150,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    num_return_sequences=n_samples,
                    pad_token_id=self.tokenizer.pad_token_id
                )
            for i in range(n_samples):
                seq = sample_outputs[i, input_length:]
                sampled_answers.append(self.tokenizer.decode(seq, skip_special_tokens=True))
        
        return main_answer, token_logprobs, sampled_answers

class OpenAIBackend(BaseLLMBackend):
    def __init__(self, model_name="gpt-4o-mini"):
        # pyrefly: ignore [missing-import]
        import openai
        self.client = openai.OpenAI()
        self.model_name = model_name

    def generate_answers(self, prompt: str, n_samples: int = 3, fast_mode: bool = False):
        messages = [
            {"role": "system", "content": "You are a helpful assistant. Answer the questions accurately and concisely."},
            {"role": "user", "content": prompt}
        ]
        
        # 1. Main generation with logprobs
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=0.0,
            logprobs=True,
            top_logprobs=1,
            max_tokens=150
        )
        main_answer = response.choices[0].message.content
        token_logprobs = [
            token.logprob for token in response.choices[0].logprobs.content
        ]
        
        sampled_answers = []
        if not fast_mode and n_samples > 1:
            # 2. Sampled generation
            sample_response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.7,
                n=n_samples,
                max_tokens=150
            )
            sampled_answers = [choice.message.content for choice in sample_response.choices]
            
        return main_answer, token_logprobs, sampled_answers

def get_llm_backend(use_openai=False):
    if use_openai or os.environ.get("USE_OPENAI") == "1":
        return OpenAIBackend()
    else:
        return HuggingFaceBackend()
