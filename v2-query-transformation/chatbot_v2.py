# Version 2
# Improved chatbot reasoning by implementing individual decomposition
# Connected chatbot to LangSmith for tracing

import os
import streamlit as st
from langchain_community.vectorstores import Chroma
from langchain.prompts import ChatPromptTemplate
from langchain_community.llms.ollama import Ollama
from langchain.load import dumps, loads
from operator import itemgetter
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from embedding_function import get_embedding_function

CHROMA_PATH = './chroma'
os.environ['LANGCHAIN_PROJECT'] = 'Chatbot Prototype'
os.environ['LANGCHAIN_TRACING_V2'] = 'true'
os.environ['LANGCHAIN_ENDPOINT'] = 'https://api.smith.langchain.com'
os.environ['LANGCHAIN_API_KEY'] = 'lsv2_pt_*******************************************'

st.set_page_config(page_icon=':bookmark_tabs:', page_title='IBPAP PDF Chatbot')

# Load and cache saved PDFs as reference, and return a retriever
@st.cache_resource(show_spinner=False)
def load_pdfs():
    with st.spinner(
        text="Loading PDF database"
    ):
        vectorstore = Chroma(persist_directory=CHROMA_PATH, embedding_function=get_embedding_function())
        retriever = vectorstore.as_retriever(search_kwargs={'k': 5})

        return retriever

docs = load_pdfs()


# Define the function for decomposing prompts
def decompose_prompt(prompt):
    # Decompose the given prompt and pass it to the LLM
    generate_decomposed_prompt = (
        prompt_decomposition 
        | llm 
        | StrOutputParser() 
        | (lambda x: x.split("\n"))
    )
    sub_questions = generate_decomposed_prompt.invoke({'question':prompt})

    return sub_questions


# Define the function for performing RAG on individual subquestions
def independent_rag(prompt):
    # Define a variable for the generated subquestions
    sub_questions = decompose_prompt(prompt)

    # Initialize a list to hold individual results
    rag_results = []

    for sub_question in sub_questions:
        # Create a RAG chain for answering sub-questions
        sub_chain = (
            {"context": docs, "question": RunnablePassthrough()}
            | answer
            | llm
            | StrOutputParser()
        )

        # Use the retrieved documents to answer the sub-question via a RAG chain, and append it to the list
        sub_answer = sub_chain.invoke(sub_question)
        rag_results.append(sub_answer)
    
    return rag_results, sub_questions


# Define the function for formatting question-answer pairs
def format_qa_pairs(questions, answers):
    """Format Q and A pair"""
    
    formatted_string = ""
    for i, (question, answer) in enumerate(zip(questions, answers), start=1):
        formatted_string += f"Question {i}: {question}\nAnswer {i}: {answer}\n\n"
    
    return formatted_string.strip()


# Create the query template for decomposing prompts
decomposition_template = """You are a helpful assistant that generates multiple sub-questions related to an input question. 
\n\n
The goal is to break down the input into a set of sub-problems / sub-questions that can be answered in isolation. 
The answers to these sub-questions will be used to synthesize a final, comprehensive answer to the original input question. 
\n\n
Generate exactly three sub-questions. Question: \n
{question} 
\n\n
Give only the list of sub-questions, and output nothing else. 
\n\n
Answer:
"""
prompt_decomposition = ChatPromptTemplate.from_template(decomposition_template)


# Create the query template for answering sub-questions
answer_template = """You are an assistant for question-answering tasks. 
Answer the question based only on the following context: \n
{context} 
\n\n
If you don't know the answer, just say that you don't know. 
Use three sentences maximum and keep the answer concise. Question: \n
{question} 
\n\n
Answer:"
"""
answer = ChatPromptTemplate.from_template(answer_template)


# Create the query template for answering user prompts
query_template = """You are an assistant for question-answering tasks. 
Here is a set of three Q+A pairs: \n
{context}
\n\n
Use these to synthesize a final, comprehensive answer to the following question. Question: \n
{question}
\n\n
If you cannot synthesize a final answer, because two or more questions lack answers, output the following phrase: \n
"I don't have a precise answer to your question. Please contact ********** or ********** at **********"
\n\n
Use three to five sentences maximum and keep the answer concise. Answer:
"""
query = ChatPromptTemplate.from_template(query_template)


# Setup the LLM to be used
llm = Ollama(model="llama3", temperature=0)


# Setup app title
st.title(":bookmark_tabs: IBPAP PDF Chatbot")


# Setup session state variable to hold all previous messages
if 'messages' not in st.session_state:
    st.session_state.messages = []


# Display all messages in history
for message in st.session_state.messages:
    st.chat_message(message['role']).markdown(message['content'])


# Build prompt input template to hold user input
prompt = st.chat_input("What do you want to know about the IT-BPM industry?")
if prompt:
    # If user hits enter, display prompt and store in state
    st.chat_message('user').markdown(prompt)
    st.session_state.messages.append({'role':'user', 'content':prompt})

    # Get lists of the sub-questions and their respective answers
    answers, sub_questions = independent_rag(prompt)

    # Format the sub-questions and answers and use them as context
    context = format_qa_pairs(sub_questions, answers)

    # Create a chain for the final response and pass the original prompt and question
    response_chain = (
        query 
        | llm 
        | StrOutputParser()
    )
    response = response_chain.invoke({'context': context, 'question': prompt})

    # Display and store LLM response
    st.chat_message('assistant').markdown(response)
    st.session_state.messages.append({'role':'assistant', 'content':response})

# try adding a functionality to clear the page