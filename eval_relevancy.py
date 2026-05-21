import os
import asyncio
from langchain_openai import ChatOpenAI
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from ragas import SingleTurnSample
from ragas.metrics.collections import ResponseRelevancy
from dotenv import load_dotenv

load_dotenv()

async def run_evaluation():
    # 1. Initialize Groq Judge
    api_key = os.getenv("GROQ_API_KEY", "your-api-key")
    evaluator_llm = ChatOpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1",
        model="llama-3.3-70b-versatile",
        temperature=0
    )

    print("Loading FastEmbed locally (this takes seconds and runs on CPU)...")
    # 2. Initialize FastEmbed for lightning-fast, lightweight local embeddings
    # BAAI/bge-small-en-v1.5 is a highly efficient 384-dimension model
    embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    
    # 3. Initialize Response Relevancy Metric
    relevancy_metric = ResponseRelevancy(llm=evaluator_llm, embeddings=embeddings)

    # 4. Define the User Query
    user_query = "How do I configure the API timeout in the new gateway?"

    # 5. Sample 1: The Helpful Answer (Highly Relevant)
    good_sample = SingleTurnSample(
        user_input=user_query,
        response="You can configure the API timeout by setting the 'timeout_ms' parameter in the gateway.yaml file."
    )

    # 6. Sample 2: The Evasive/Unhelpful Answer (Low Relevance)
    bad_sample = SingleTurnSample(
        user_input=user_query,
        response="I am sorry, but the provided context does not contain information about the API timeout configuration."
    )

    # 7. Execute the Evaluation
    print("\nEvaluating Sample 1 (Helpful)...")
    good_score = await relevancy_metric.single_turn_ascore(good_sample)
    
    print("Evaluating Sample 2 (Evasive)...")
    bad_score = await relevancy_metric.single_turn_ascore(bad_sample)

    print("\n--- RESULTS ---")
    print(f"Helpful Sample Relevancy Score: {good_score}")
    print(f"Evasive Sample Relevancy Score: {bad_score}")

if __name__ == "__main__":
    asyncio.run(run_evaluation())