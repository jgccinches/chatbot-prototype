#import custom_embeddings as embedding_functions

    # embeddings = embedding_functions.CohereEmbeddingFunction(
    #     api_key='sFWr8q4NqFDlJ5WojqHvQC8k6qvv5eQLXc7tNylu', 
    #     model_name='embed-english-v3.0'
    # )

import os
from langchain_huggingface import HuggingFaceEndpoint
from langchain_community.llms.ollama import Ollama
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

os.environ['LANGCHAIN_PROJECT'] = 'Testing'
os.environ['LANGCHAIN_TRACING_V2'] = 'true'
os.environ['LANGCHAIN_ENDPOINT'] = 'https://api.smith.langchain.com'
os.environ['LANGCHAIN_API_KEY'] = 'lsv2_pt_*******************************************'

def main():
    llm = HuggingFaceEndpoint(
    repo_id="microsoft/Phi-3-mini-4k-instruct", 
    task='question-answering', 
    temperature=0.001, 
    repetition_penalty=1.03, 
    stop_sequences=[
      "<|end|>",
      "<|user|>",
      "\n---",
      "\n##",
    ], 
    return_full_text=False, 
    do_sample=False, 
    verbose=False, 
    huggingfacehub_api_token='hf_**********************************', 
)

    # llm = Ollama(model="phi3:mini", temperature=0)

    template = """{question}"""
    prompt = ChatPromptTemplate.from_template(template)
    question = """
    <|system|>
    You are an assistant for question-answering tasks. Answer a question based only on the given context.
    
    Context: 
    **********

    ---

    In a maximum of three sentences, answer the following question. If you don't know the answer, output only the following phrase, and nothing else: 
    "I cannot answer your question. Please contact ********** or ********** at **********"<|end|>
    <|user|>
    Question: what is the everest group?<|end|>
    <|assistant|>
    Answer:
    """

    #chain = prompt | llm | StrOutputParser()
    chain = llm | StrOutputParser()

    response = chain.invoke(question)

    print(response)
    
if __name__ == "__main__":
    main()