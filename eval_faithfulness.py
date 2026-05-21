import os
import asyncio
from langchain_openai import ChatOpenAI
from ragas import SingleTurnSample
from ragas.metrics.collections import Faithfulness
from dotenv import load_dotenv

load_dotenv()

async def run_evaluation():
    # 1. Initialize your custom Groq client via LangChain wrapper for Ragas compatibility
    # Ensure you set export GROQ_API_KEY="your_key" in your terminal
    api_key = os.getenv("GROQ_API_KEY")
    
    evaluator_llm = ChatOpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1",
        model="llama-3.3-70b-versatile", # Using a large model for the Judge is recommended
        temperature=0
    )

    # 2. Initialize the Faithfulness Metric with your Groq LLM
    faithfulness_metric = Faithfulness(llm=evaluator_llm)

    # 3. Define the Shared Context (The ground truth retrieved from the Vector DB)
    retrieved_docs = [
        "The V2 database migration requires 16GB of RAM. The server must be taken offline during the process."
    ]

    # 4. Sample 1: The Good LLM (Sticks to the context)
    good_sample = SingleTurnSample(
        user_input="What are the requirements for the V2 database migration?",
        retrieved_contexts=retrieved_docs,
        response="To run the V2 migration, you need 16GB of RAM and must take the server offline."
    )

    # 5. Sample 2: The Hallucinating LLM (Injects a fake timeframe not in the context)
    bad_sample = SingleTurnSample(
        user_input="What are the requirements for the V2 database migration?",
        retrieved_contexts=retrieved_docs,
        response="To run the V2 migration, you need 16GB of RAM, take the server offline, and it will take exactly 2 hours to complete."
    )

    # 6. Execute the Evaluation
    print("Evaluating Sample 1 (Faithful)...")
    good_score = await faithfulness_metric.single_turn_ascore(good_sample)
    
    print("Evaluating Sample 2 (Hallucination)...")
    bad_score = await faithfulness_metric.single_turn_ascore(bad_sample)

    print("\n--- RESULTS ---")
    print(f"Faithful Sample Score: {good_score}")
    print(f"Hallucinated Sample Score: {bad_score}")

if __name__ == "__main__":
    asyncio.run(run_evaluation())