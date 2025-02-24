from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from sklearn.metrics import accuracy_score, roc_auc_score, precision_recall_curve
import numpy as np

class PromptOptimizer:
    def __init__(self, ref_model_name="gpt2", scorer_model_name="distilbert-base-uncased", max_steps=5):
        """
        Initialize the PromptOptimizer with reference and scorer LLMs.

        Args:
            ref_model_name (str): Name of the reference LLM for prompt generation.
            scorer_model_name (str): Name of the scorer LLM for prompt evaluation.
            max_steps (int): Maximum number of optimization steps.
        """
        # Load tokenizer and model for reference LLM (prompt generation)
        self.ref_tokenizer = AutoTokenizer.from_pretrained(ref_model_name)
        self.ref_model = AutoModelForCausalLM.from_pretrained(ref_model_name)
        # Load tokenizer and model for scorer LLM (prompt evaluation)
        self.scorer_tokenizer = AutoTokenizer.from_pretrained(scorer_model_name)
        self.scorer_model = AutoModelForCausalLM.from_pretrained(scorer_model_name)
        self.max_steps = max_steps
        # Define multi-dimensional metrics for evaluation
        self.metrics = ["accuracy", "roc", "pr_p", "ece"]
        # Assign equal weights to each metric
        self.weights = {m: 1/len(self.metrics) for m in self.metrics}

    def generate_candidate_prompts(self, history_prompts, task_desc, num_prompts=8):
        """
        Generate candidate prompts using the reference LLM based on history and task description.

        Args:
            history_prompts (list): List of (prompt, score) tuples from previous iterations.
            task_desc (str): Description of the task to guide prompt generation.
            num_prompts (int): Number of candidate prompts to generate.

        Returns:
            list: List of generated candidate prompts.
        """
        # Construct input text for the reference LLM
        input_text = f"Task: {task_desc}\nPrevious Prompts and Scores:\n"
        for prompt, score in history_prompts:
            input_text += f"Prompt: {prompt}, Score: {score}\n"
        input_text += "Generate new prompts to improve performance:"

        # Tokenize input and generate new prompts
        inputs = self.ref_tokenizer(input_text, return_tensors="pt")
        outputs = self.ref_model.generate(**inputs, max_new_tokens=50, num_return_sequences=num_prompts)
        # Extract and clean generated prompts
        return [self.ref_tokenizer.decode(out, skip_special_tokens=True).split("Generate new prompts")[1].strip()
                for out in outputs]

    def evaluate_prompt(self, prompt, dataset):
        """
        Evaluate a prompt's effectiveness on a dataset using the scorer LLM.

        Args:
            prompt (str): The prompt to evaluate.
            dataset (list): List of (input, label) tuples.

        Returns:
            dict: Dictionary of metric scores.
        """
        inputs, labels = zip(*dataset)
        predictions = []
        logits = []

        # Process each input with the prompt
        for inp in inputs:
            full_input = f"{prompt}\n{inp}"
            input_ids = self.scorer_tokenizer(full_input, return_tensors="pt", truncation=True, max_length=512)
            with torch.no_grad():
                output = self.scorer_model(**input_ids).logits
            # Assume binary classification; take probability of "positive" class
            pred = torch.softmax(output, dim=-1)[0, 1].item()
            predictions.append(1 if pred > 0.5 else 0)
            logits.append(pred)

        # Convert labels to binary (1 for positive, 0 for negative)
        labels = [1 if l == "positive" else 0 for l in labels]
        return self.compute_metrics(predictions, logits, labels)

    def compute_metrics(self, preds, logits, labels):
        """
        Compute multi-dimensional metrics for prompt evaluation.

        Args:
            preds (list): Binary predictions (0 or 1).
            logits (list): Probability scores from the model.
            labels (list): True binary labels.

        Returns:
            dict: Dictionary of computed metric values.
        """
        metrics = {}
        metrics["accuracy"] = accuracy_score(labels, preds)
        metrics["roc"] = roc_auc_score(labels, logits)
        precision, recall, _ = precision_recall_curve(labels, logits)
        metrics["pr_p"] = np.mean(precision)  # Simplified precision-recall for positive class
        # Simplified Expected Calibration Error (ECE)
        metrics["ece"] = 1 - np.mean(np.abs(np.array(logits) - np.array(labels)))
        return metrics

    def optimize(self, dataset, task_desc, stage="source"):
        """
        Main optimization loop to generate optimal prompts.

        Args:
            dataset (list): Dataset of (input, label) tuples.
            task_desc (str): Task description for prompt generation.
            stage (str): Optimization stage ("source" or "target").

        Returns:
            list: List of best prompts found during optimization.
        """
        # Initialize with a basic prompt and score
        history_prompts = [("Classify the input text.", 0.5)]
        best_prompts = []
        best_score = -float("inf")

        # Iterate up to max_steps
        for step in range(self.max_steps):
            # Generate candidate prompts
            candidates = self.generate_candidate_prompts(history_prompts, task_desc)
            scores = []
            for cand in candidates:
                # Evaluate each candidate prompt
                metrics = self.evaluate_prompt(cand, dataset)
                # Compute composite score using weighted metrics
                score = sum(self.weights[m] * metrics[m] for m in self.metrics)
                scores.append((cand, score))
                history_prompts.append((cand, score))

            # Select the best prompt from this iteration
            top_prompt, top_score = max(scores, key=lambda x: x[1])
            if top_score > best_score:
                best_score = top_score
                best_prompts.append(top_prompt)
            else:
                # Stop if no improvement is observed
                break

            # Print progress
            print(f"Step {step+1}, Stage: {stage}, Best Prompt: {top_prompt}, Score: {top_score}")

        return best_prompts
