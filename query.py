import argparse
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
# from langchain_community.llms import Ollama
from langchain_ollama import OllamaLLM
# from langchain.prompts import ChatPromptTemplate
from langchain_core.prompts import ChatPromptTemplate

CHROMA_PATH = "./chroma_db"

PROMPT_TEMPLATE = """
Answer the question based only on the following context:

{context}

---

Question: {question}
"""

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query_text", type=str, help="The question to ask")
    args = parser.parse_args()
    query_text = args.query_text

    # 1. Prepare DB
    embedding_function = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)

    # 2. Search
    results = db.similarity_search_with_relevance_scores(query_text, k=3)
    if not results or results[0][1] < 0.2: # Threshold
        print("Unable to find relevant context.")
        # Optional: Allow LLM to answer without context? 
        # For strict RAG, we usually want it to fail or admit ignorance.
        # But let's proceed with what we have if any, or just exit.
        if not results:
             return

    context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])
    
    # 3. Prompt LLM
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=query_text)

    model = OllamaLLM(model="llama2:7b", base_url="http://localhost:11434")
    
    print("\nThinking...\n")
    response_text = model.invoke(prompt)

    sources = [doc.metadata.get("source", None) for doc, _score in results]
    formatted_response = f"Response: {response_text}\n\nSources: {sources}"
    print(formatted_response)

if __name__ == "__main__":
    main()
