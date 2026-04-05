from langchain_openai import OpenAIEmbeddings
from langchain_community.embeddings.ollama import OllamaEmbeddings

def get_embedding_function():
    #embeddings = OpenAIEmbeddings(model="text-embedding-3-small", openai_api_key="sk-proj-************************************************")
    embeddings = OllamaEmbeddings(model="mxbai-embed-large")

    return embeddings

