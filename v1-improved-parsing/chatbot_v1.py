# Version 1
# Improved PDF parsing by implementing LlamaParse in place of PyPDF

import streamlit as st
from langchain_community.vectorstores import Chroma
from langchain.prompts import ChatPromptTemplate
from langchain_community.llms.ollama import Ollama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from embedding_function import get_embedding_function

CHROMA_PATH = './chroma'

# Load and cache saved PDFs as reference, and return a retriever
@st.cache_resource(show_spinner=False)
def load_pdfs():
    with st.spinner(
        text="Loading PDF database"
    ):
        vectorstore = Chroma(persist_directory=CHROMA_PATH, embedding_function=get_embedding_function())
        retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

        return retriever

docs = load_pdfs()

# Setup the LLM to be used
llm = Ollama(model="llama3", temperature=0)

# Setup the query from a template
template = """Answer the question based only on the following context:
{context}

Question: {question}
"""
query = ChatPromptTemplate.from_template(template)

# Setup app title
st.title('IBPAP PDF Chatbot')

# Setup session state variable to hold all previous messages
if 'messages' not in st.session_state:
    st.session_state.messages = []

# Display all messages in history
for message in st.session_state.messages:
    st.chat_message(message['role']).markdown(message['content'])

# Build prompt input template to hold user input
prompt = st.chat_input('What do you want to know?')
if prompt:
    # If user hits enter, display prompt and store in state
    st.chat_message('user').markdown(prompt)
    st.session_state.messages.append({'role':'user', 'content':prompt})

    # Setup the prompt chain and send it to the LLM
    rag_chain = (
        {"context": docs, "question": RunnablePassthrough()}
        | query
        | llm
        | StrOutputParser()
    )
    response = rag_chain.invoke(prompt)

    # Display and store LLM response
    st.chat_message('assistant').markdown(response)
    st.session_state.messages.append({'role':'assistant', 'content':response})

# try adding a functionality to clear the page

