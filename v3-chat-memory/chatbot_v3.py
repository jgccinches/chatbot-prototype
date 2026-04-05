# Version 3
# Added chat memory
# Updated templates
# Added functionality to clear message history

import os
import streamlit as st
from langchain_community.chat_message_histories import StreamlitChatMessageHistory
from langchain_community.vectorstores import Chroma
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.llms.ollama import Ollama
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
    with st.spinner(text="Loading PDF database"):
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
    for (question, answer) in zip(questions, answers):
        formatted_string += f"Question: {question}\nAnswer: {answer}\n\n"
    
    return formatted_string.strip()


# Define a function for returning a runnable with history
def chain_with_history(chain):
    wrapped_chain = RunnableWithMessageHistory(
        chain,
        lambda session_id: history,
        input_messages_key='question',
        history_messages_key='history'
    )

    return wrapped_chain


# Create the query template for decomposing prompts
decomposition_template = """You are a helpful assistant that generates multiple sub-questions related to an input question. 

The goal is to break down the input into a set of sub-problems / sub-questions that can be answered in isolation. The answers to these sub-questions will be used to synthesize a final, comprehensive answer to the original input question. 

Generate exactly three sub-questions. Output only the list of sub-questions. Do not output the original question, or anything else that is not a sub-question.
Question: {question} 

Answer:
"""
prompt_decomposition = ChatPromptTemplate.from_template(decomposition_template)


# Create the query template for answering sub-questions
answer_template = """You are an assistant for question-answering tasks. Answer the question based only on the following context: 

{context} 


Question: {question} 

If you don't know the answer, output only the following phrase, and nothing else: 
"There is not enough information." 

Use three sentences maximum and keep the answer concise. 
Answer:"
"""
answer = ChatPromptTemplate.from_template(answer_template)


# Create the query template for answering user prompts
query_template = """You are an assistant for question-answering tasks. Here is a set of three Q+A pairs: 

{context} 


Use these to synthesize a final, comprehensive answer to the following question. 
Question: {question} 

If all answers in the provided context lack information, refer to the chat history. If you still cannot synthesize a final answer, output the following phrase: 
"I cannot answer your question. Please contact ********** or ********** at **********" 

Use three to five sentences maximum and keep the answer concise. Output only the final answer.
Answer:
"""
query = ChatPromptTemplate.from_messages(
    [
        ('system', "You are an AI chatbot providing answers to queries based on a set of PDFs. You also have access to the chat history, which you can draw on to supplement responses."),
        MessagesPlaceholder(variable_name='history'),
        ('human', query_template)
    ]
)


# Setup the LLM and chat history
llm = Ollama(model="llama3", temperature=0)
history = StreamlitChatMessageHistory(key='chat_messages')


# Clears chat history if clicked
if st.button(label="Clear chat history"):
    history.clear()
    st.rerun()


# Setup app title
st.title(":bookmark_tabs: IBPAP PDF Chatbot")


# Display all messages in history
avatars = {"human": "user", "ai": "assistant"}
for message in history.messages:
    st.chat_message(avatars[message.type]).markdown(message.content)


# Build prompt input template to hold user input
if prompt := st.chat_input("What do you want to know about the IT-BPM industry?"):
    # If user hits enter, display prompt and store in state
    st.chat_message('user').write(prompt)
    
    config = {'configurable': {'session_id': 'any'}}
    history.add_user_message(prompt)

    # Get lists of the sub-questions and their respective answers
    answers, sub_questions = independent_rag(prompt)

    # Format the sub-questions and answers and use them as context
    context = format_qa_pairs(sub_questions, answers)

    # Create a chain for the final response and pass the original prompt and question
    response_chain = (
        query 
        | llm 
        | StrOutputParser() 
        | (lambda x: x.replace("$", "\$"))
    )
    response = chain_with_history(response_chain).invoke({'context': context, 'question': prompt}, config)

    # Display and store LLM response
    st.chat_message('assistant').write(response)
    history.add_ai_message(response)

