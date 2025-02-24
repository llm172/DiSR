import numpy as np
from prompt_optimizer import PromptOptimizer

# Simulated source and target task datasets for demonstration
np.random.seed(42)
source_data = {
    "task1": [(f"Classify this text: {i}", "positive" if i % 2 == 0 else "negative") for i in range(20)],
    "task2": [(f"Sentiment analysis: {i}", "positive" if i % 3 == 0 else "negative") for i in range(20)]
}
target_data = {
    "task1": [(f"Evaluate sentiment: {i}", "positive" if i % 2 == 0 else "negative") for i in range(10)]
}

def main():
    # Initialize the PromptOptimizer with specified models and max optimization steps
    optimizer = PromptOptimizer(ref_model_name="gpt2", scorer_model_name="distilbert-base-uncased", max_steps=3)

    # Combine all source task data into a single dataset
    source_dataset = [(q, a) for task in source_data.values() for q, a in task]
    # Combine all target task data into a single dataset
    target_dataset = [(q, a) for task in target_data.values() for q, a in task]

    # Source Prompt Construction Phase
    print("=== Source Prompt Construction ===")
    source_task_desc = "Perform sentiment classification on various texts."
    source_prompts = optimizer.optimize(source_dataset, source_task_desc, stage="source")

    # Target Prompt Generation Phase
    print("\n=== Target Prompt Generation ===")
    target_task_desc = "Evaluate sentiment for specific texts."
    target_prompts = optimizer.optimize(target_dataset, target_task_desc, stage="target")

    # Display final results
    print("\nFinal Source Prompts:", source_prompts)
    print("Final Target Prompts:", target_prompts)

if __name__ == "__main__":
    main()
