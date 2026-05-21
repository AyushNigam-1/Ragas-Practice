import os
from openai import OpenAI
from langchain_core.documents import Document
from ragas.llms import llm_factory
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from ragas.testset import TestsetGenerator
from dotenv import load_dotenv

load_dotenv()

def generate_synthetic_data():
    # 1. llm_factory with raw OpenAI client pointing to Groq
    groq_client = OpenAI(
        api_key=os.getenv("GROQ_API_KEY"),
        base_url="https://api.groq.com/openai/v1",
    )
    generator_llm = llm_factory(
        model="llama-3.3-70b-versatile",
        client=groq_client,
    )

    # 2. Ragas-native HuggingFaceEmbeddings (no LangchainEmbeddingsWrapper needed)
    print("Loading embeddings...")
    embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")

    # 3. TestsetGenerator with modern API
    generator = TestsetGenerator(
        llm=generator_llm,
        embedding_model=embeddings,
    )

    # 4. Source documents
    docs = [
    Document(
        page_content="""AgentMoat Security Policy v2.0

        1. Sandboxing Requirements
        All autonomous agents must execute within a sandboxed Docker container with restricted system calls. 
        Containers must have no access to the host network by default and must use read-only filesystems 
        unless explicitly granted write permissions to specific mount points approved by the security team.

        2. Production Deployment Approval
        Agents deployed to production require a manual approval step by a Level 3 AI Architect. 
        The architect must review the agent's intended capabilities, resource limits, and API access scope 
        before granting deployment clearance. Approvals are logged in the audit trail and expire after 90 days.

        3. External API Access Control
        If an agent attempts to access external APIs not on the whitelist, the connection will be blocked 
        by the filtering proxy and an alert sent to the DevOps channel immediately. The whitelist is 
        maintained in the AgentMoat control plane and updated only through a reviewed pull request process.

        4. Memory and Data Handling
        Agents must not persist sensitive user data beyond the scope of a single session unless a 
        data retention policy has been explicitly approved. All inter-agent communication must be 
        encrypted in transit using TLS 1.3 or higher.

        5. Incident Response
        Any policy violation triggers an automatic quarantine of the offending agent process. 
        The on-call AI Safety Engineer is paged within 5 minutes. A post-incident review is 
        mandatory within 48 hours of any quarantine event.""",
        metadata={"source": "AgentMoat_Docs", "topic": "Security"},
    )
]

    print("Synthesizing Knowledge Graph and generating test questions...")
    testset = generator.generate_with_langchain_docs(
        documents=docs,
        testset_size=2,
    )

    df = testset.to_pandas()
    print("\n--- SYNTHETIC TESTSET GENERATED ---")
    for index, row in df.iterrows():
        print(f"\nSample {index + 1}:")
        print(f"Generated Question: {row['user_input']}")
        print(f"Reference Answer:   {row['reference']}")
        print(f"Synthesizer Used:   {row['synthesizer_name']}")

if __name__ == "__main__":
    generate_synthetic_data()