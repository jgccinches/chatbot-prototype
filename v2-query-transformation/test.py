from populate_db import llama_parse_md
from populate_db import load_documents
from populate_db import split_text
from populate_db import save_to_chroma
from populate_db import clear_md

from langchain_community.document_loaders import DirectoryLoader, UnstructuredMarkdownLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain_community.vectorstores import Chroma
from llama_parse import LlamaParse

from os import listdir
from os.path import isfile, join
from embedding_function import get_embedding_function
from pathlib import Path

import os
import shutil

DATA_PATH = './data'
CHROMA_PATH = './chroma'
MD_PATH = './markdown'
openai_api_key = 'sk-proj-************************************************'
llamaparse_api_key = 'llx-************************************************'

def main():
    print('\n>> Ingesting documents <<')
    documents = load_documents()
    chunks = split_text(documents)

    print('\n>> Storing chunked documents <<')
    save_to_chroma(chunks)

    print('\n>> Clearing temporary .md files <<')
    clear_md()

    print(f'\nSuccessfully stored {len(documents)} PDFs in database')

if __name__ == "__main__":
    main()