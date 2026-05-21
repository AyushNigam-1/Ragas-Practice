import os
import asyncio
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import ContextPrecisionWithReference
from dotenv import load_dotenv

load_dotenv()

async def run_evaluation():
    groq_client = AsyncOpenAI(
        api_key=os.getenv("GROQ_API_KEY"),
        base_url="https://api.groq.com/openai/v1",
    )

    evaluator_llm = llm_factory(
        model="llama-3.3-70b-versatile",
        client=groq_client,
    )

    precision_metric = ContextPrecisionWithReference(llm=evaluator_llm)

    user_query = "Where is the Eiffel Tower located?"
    reference_answer = "The Eiffel Tower is located in Paris, France."

    relevant_chunk = "The Eiffel Tower, a wrought-iron lattice tower on the Champ de Mars, is located in Paris."
    noise_chunk_1 = "The Colosseum is an elliptical amphitheatre in the centre of the city of Rome, Italy."
    noise_chunk_2 = "The Statue of Liberty is a colossal neoclassical sculpture on Liberty Island in New York Harbor."
    noise_chunk_3 = "The Great Wall of China is a series of fortifications built across the historical northern borders."

    # ragas 0.4.x takes plain dicts, not SingleTurnSample
    good_sample = {
        "user_input": user_query,
        "reference": reference_answer,
        "retrieved_contexts": [relevant_chunk, noise_chunk_1, noise_chunk_2, noise_chunk_3],
    }

    bad_sample = {
        "user_input": user_query,
        "reference": reference_answer,
        "retrieved_contexts": [noise_chunk_1, noise_chunk_2, noise_chunk_3, relevant_chunk],
    }

    print("Evaluating Sample 1 (Perfect Ranking)...")
    good_score = await precision_metric.ascore(
        user_input=user_query,
        reference=reference_answer,
        retrieved_contexts=[relevant_chunk, noise_chunk_1, noise_chunk_2, noise_chunk_3],
    )

    print("Evaluating Sample 2 (Buried Signal)...")
    bad_score = await precision_metric.ascore(
        user_input=user_query,
        reference=reference_answer,
        retrieved_contexts=[noise_chunk_1, noise_chunk_2, noise_chunk_3, relevant_chunk],
    )

    print("\n--- RESULTS ---")
    print(f"Perfect Ranking Context Precision Score: {good_score.value:.4f}")
    print(f"Buried Signal Context Precision Score:   {bad_score.value:.4f}")

    print(f"\nPerfect Ranking: {good_score.value:.4f} | Reason: {good_score.reason}")
    print(f"Buried Signal:   {bad_score.value:.4f} | Reason: {bad_score.reason}")

if __name__ == "__main__":
    asyncio.run(run_evaluation())