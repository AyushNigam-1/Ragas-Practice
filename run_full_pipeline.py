import os
import asyncio
from openai import AsyncOpenAI
from ragas.embeddings import LangchainEmbeddingsWrapper  # add this import
from ragas.llms import llm_factory
from ragas import SingleTurnSample
from ragas.metrics.collections import AnswerCorrectness
from dotenv import load_dotenv
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings

load_dotenv()
async def run_evaluation():
    # 1. Initialize native AsyncOpenAI client pointing to Groq
    api_key = os.getenv("GROQ_API_KEY", "your-api-key")
    groq_client = AsyncOpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1"
    )

    # 2. Use Ragas' modern llm_factory to create an InstructorLLM
    evaluator_llm = llm_factory(
        model="llama-3.3-70b-versatile", 
        client=groq_client
    )

    # 3. Answer Correctness requires embeddings for the Semantic Similarity prong
    print("Loading FastEmbed...")
    embeddings = LangchainEmbeddingsWrapper(
        FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    )
    # 4. Initialize the Answer Correctness Metric
    correctness_metric = AnswerCorrectness(llm=evaluator_llm, embeddings=embeddings)

    # 5. Define the query and ground truth
    user_query = "What is the capital of Japan and its population?"
    reference_answer = "The capital of Japan is Tokyo, with a population of approximately 14 million."

    # Sample 1: Perfect match
    good_sample = SingleTurnSample(
        user_input=user_query,
        response="Tokyo is the capital of Japan and it has about 14 million residents.",
        reference=reference_answer
    )

    # Sample 2: Semantically similar but factually deficient (Missing population)
    bad_sample = SingleTurnSample(
        user_input=user_query,
        response="The capital of Japan is Tokyo.",
        reference=reference_answer
    )

    # 6. Execute the Evaluation
    # 6. Execute the Evaluation
    print("\nEvaluating Sample 1 (Perfect Match)...")
    good_score = await correctness_metric.ascore(
        user_input=good_sample.user_input,
        response=good_sample.response,
        reference=good_sample.reference
    )

    print("Evaluating Sample 2 (Factually Deficient)...")
    bad_score = await correctness_metric.ascore(
        user_input=bad_sample.user_input,
        response=bad_sample.response,
        reference=bad_sample.reference
    )

    print("\n--- RESULTS ---")
    print(f"Perfect Match Correctness Score: {good_score}")
    print(f"Deficient Match Correctness Score: {bad_score}")

if __name__ == "__main__":
    asyncio.run(run_evaluation())