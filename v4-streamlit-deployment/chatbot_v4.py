# Version 4
# Improved for streamlit use (username/password)
# Changed vector database implementation to reinitialize Chroma every startup
# Switched embeddings to use Cohere
# Reverted query transformation

import os
import yaml
import streamlit as st
import streamlit_authenticator as stauth
from yaml.loader import SafeLoader
from langchain_community.chat_message_histories import StreamlitChatMessageHistory
from langchain_chroma import Chroma
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_huggingface import HuggingFaceEndpoint
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from operator import itemgetter

from embedding_function import get_embedding_function
from populate_db import load_documents, split_text, calculate_chunk_ids

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['LANGCHAIN_PROJECT'] = 'Chatbot Prototype'
os.environ['LANGCHAIN_TRACING_V2'] = 'true'
os.environ['LANGCHAIN_ENDPOINT'] = 'https://api.smith.langchain.com'
os.environ['LANGCHAIN_API_KEY'] = 'lsv2_pt_*******************************************'

st.set_page_config(page_icon=':bookmark_tabs:', page_title='IBPAP PDF Chatbot')

# Load and cache saved PDFs as reference, and return a retriever
@st.cache_resource(show_spinner=False)
def load_pdfs():
    with st.spinner(text="Loading PDF database"):
        # Load and split the markdown files
        files = load_documents()
        documents = split_text(files)
        ids = [document.metadata['id'] for document in calculate_chunk_ids(documents)]

        # Load the chunked files into Chroma
        vectorstore = Chroma.from_documents(documents=documents, ids=ids, embedding=get_embedding_function())
        retriever = vectorstore.as_retriever(search_kwargs={'k': 5})

        return retriever

retriever = load_pdfs()


# Define a function for returning a runnable with history
def chain_with_history(chain):
    wrapped_chain = RunnableWithMessageHistory(
        chain,
        lambda session_id: history,
        input_messages_key='question',
        history_messages_key='history'
    )

    return wrapped_chain


# Define a function for formatting context
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


# Create the query template for answering user prompts
query_template = """
<|system|>
You are an assistant for question-answering tasks. Answer the question based only on the following context: 

{context} 

---

In a maximum of three sentences, answer the following question. If you cannot answer the question using the given context, output only the following phrase, and nothing else: 
"I cannot answer your question. Please contact ********** or ********** at **********"<|end|>
<|user|>
Question: {question}<|end|>
<|assistant|>
Answer:
"""
query = ChatPromptTemplate.from_messages(
    [
        ('system', "You are an AI chatbot providing answers to queries based on a set of PDFs. You also have access to the chat history, which you can draw on to supplement responses. Do not use information that is not found in the given context or history."),
        MessagesPlaceholder(variable_name='history'),
        ('human', query_template)
    ]
)


# Setup the LLM and chat history
llm = HuggingFaceEndpoint(
    repo_id="microsoft/Phi-3-mini-4k-instruct", 
    task='question-answering', 
    temperature=0.001, 
    repetition_penalty=1.03, 
    stop_sequences=[
      "<|end|>",
      "<|user|>",
      "\sQuestion: ",
      "\n##",
    ], 
    return_full_text=False, 
    do_sample=False, 
    verbose=False, 
    huggingfacehub_api_token='hf_**********************************', 
)
history = StreamlitChatMessageHistory(key='chat_messages')


# Load config.yaml
with open('./.streamlit/config.yaml') as file:
    config = yaml.load(file, Loader=SafeLoader)


# Creating a login widget
authenticator = stauth.Authenticate(
    config['credentials'], 
    config['cookie']['name'], 
    config['cookie']['key'], 
    config['cookie']['expiry_days']
    )
name, authentication_status, username = authenticator.login(
    'main', 
    clear_on_submit=True, 
    fields={'Form name':":bookmark_tabs: IBPAP PDF Chatbot"}
)


# Continue only if the username and password are correct
if st.session_state['authentication_status'] is None:
    st.warning("Please enter the username and password to continue")
    st.stop()
elif st.session_state['authentication_status'] is False:
    st.error("Username/password is incorrect")
    st.stop()


# Setup app title
st.title(":bookmark_tabs: IBPAP PDF Chatbot")


# Clears chat history if clicked
if st.button(label="Clear chat history"):
    history.clear()
    st.rerun()


# Display all messages in history
for message in history.messages:
    st.chat_message(message.type).markdown(message.content)


# Build prompt input template to hold user input
if prompt := st.chat_input("What do you want to know about the IT-BPM industry?"):
    # If user hits enter, display prompt and store in state
    st.chat_message('user').write(prompt)
    
    config = {'configurable': {'session_id': 'any'}}

    # Setup the chains for retrieving context
    context = itemgetter('question') | retriever | format_docs
    get_context = RunnablePassthrough.assign(context=context)

    # Setup the RAG chains and send it to the LLM
    rag_chain = get_context | query | llm | StrOutputParser()
    response = chain_with_history(rag_chain).invoke(input={'question': prompt}, config=config)

    # Display and store LLM response
    st.chat_message('assistant').write(response)