import os
import asyncio
from openai import AsyncOpenAI
from fastembed import TextEmbedding
from langchain_core.embeddings import Embeddings as LCEmbeddings
from ragas.llms import llm_factory
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics.collections import AnswerCorrectness
from dotenv import load_dotenv

load_dotenv()


class FastEmbedder(LCEmbeddings):
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model = model_name
        self._engine = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._engine.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return list(self._engine.embed([text]))[0].tolist()


async def run_evaluation():
    groq_client = AsyncOpenAI(
        api_key=os.getenv("GROQ_API_KEY"),
        base_url="https://api.groq.com/openai/v1",
    )
    evaluator_llm = llm_factory(
        model="llama-3.3-70b-versatile",
        client=groq_client,
    )
    embeddings = LangchainEmbeddingsWrapper(FastEmbedder())

    correctness_metric = AnswerCorrectness(llm=evaluator_llm, embeddings=embeddings)

    user_query = "What is the capital of Japan and its population?"
    reference_answer = "The capital of Japan is Tokyo, with a population of approximately 14 million."

    print("Evaluating Sample 1 (Perfect Match)...")
    good_score = await correctness_metric.ascore(
        user_input=user_query,
        response="Tokyo is the capital of Japan and it has about 14 million residents.",
        reference=reference_answer,
    )

    print("Evaluating Sample 2 (Factually Deficient)...")
    bad_score = await correctness_metric.ascore(
        user_input=user_query,
        response="The capital of Japan is Tokyo.",
        reference=reference_answer,
    )

    print("\n--- RESULTS ---")
    print(f"Perfect Match Correctness Score:  {good_score.value:.4f} | {good_score.reason}")
    print(f"Deficient Match Correctness Score: {bad_score.value:.4f} | {bad_score.reason}")


if __name__ == "__main__":
    asyncio.run(run_evaluation())