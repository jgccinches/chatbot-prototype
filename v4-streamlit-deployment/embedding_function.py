from langchain_cohere import CohereEmbeddings
from langchain_community.embeddings import HuggingFaceBgeEmbeddings

def get_embedding_function():
    # embeddings = CohereEmbeddings(
    #     cohere_api_key='****************************************', 
    #     model='embed-english-v3.0'
    # )

    embeddings = HuggingFaceBgeEmbeddings(model_name='BAAI/bge-en-icl')

    return embeddings