import os
import asyncio
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import ContextRecall
from dotenv import load_dotenv

load_dotenv()

async def run_evaluation():
    groq_client = AsyncOpenAI(
        api_key=os.getenv("GROQ_API_KEY"),
        base_url="https://api.groq.com/openai/v1"
    )

    evaluator_llm = llm_factory(
        model="llama-3.3-70b-versatile",
        client=groq_client
    )

    recall_metric = ContextRecall(llm=evaluator_llm)

    user_query = "What are the side effects and the recommended dosage for Medication X?"
    reference_answer = "The side effects include nausea and dizziness. The recommended dosage is 50mg daily."

    print("Evaluating Sample 1 (Complete Retrieval)...")
    good_score = await recall_metric.ascore(
        user_input=user_query,
        reference=reference_answer,
        retrieved_contexts=[
            "Medication X is known to cause nausea and dizziness in 10% of patients.",
            "For adults, the standard recommended dosage of Medication X is 50mg taken daily."
        ]
    )

    print("Evaluating Sample 2 (Incomplete Retrieval)...")
    bad_score = await recall_metric.ascore(
        user_input=user_query,
        reference=reference_answer,
        retrieved_contexts=[
            "Medication X is known to cause nausea and dizziness in 10% of patients.",
            "Medication X was officially FDA approved in the year 2021."
        ]
    )

    print("\n--- RESULTS ---")
    print(f"Complete Retrieval Recall Score:   {good_score.value:.4f} | Reason: {good_score.reason}")
    print(f"Incomplete Retrieval Recall Score: {bad_score.value:.4f} | Reason: {bad_score.reason}")

if __name__ == "__main__":
    asyncio.run(run_evaluation())