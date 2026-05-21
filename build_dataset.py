from ragas import SingleTurnSample, EvaluationDataset

def build_golden_dataset():
    # Sample 1: A successful interaction
    sample_1 = SingleTurnSample(
        user_input="How do I reset my password?",
        retrieved_contexts=["To reset your password, click 'Forgot Password' on the login screen and follow the email instructions."],
        response="You can reset it by clicking 'Forgot Password' on the login page.",
        reference="Click the 'Forgot Password' link on the login page."
    )

    # Sample 2: A hallucinated interaction (Notice the 5GB vs 10GB mismatch)
    sample_2 = SingleTurnSample(
        user_input="What is the max upload size for enterprise?",
        retrieved_contexts=["The enterprise tier allows up to 5GB per file upload."],
        response="The max upload size is 10GB for enterprise users.",
        reference="The enterprise tier allows up to 5GB."
    )

    # Group them into the EvaluationDataset wrapper
    eval_dataset = EvaluationDataset([sample_1, sample_2])
    
    # Verify the structure
    print("\n--- DATASET VERIFICATION ---")
    print(f"✅ Successfully created EvaluationDataset with {len(eval_dataset)} samples.")
    print(f"Dataset Type: {type(eval_dataset)}")
    
    # Demonstrate accessing the underlying Pydantic attributes
    print(f"\nSample 1 Query: {eval_dataset[0].user_input}")
    print(f"Sample 2 Response: {eval_dataset[1].response}")

if __name__ == "__main__":
    build_golden_dataset()