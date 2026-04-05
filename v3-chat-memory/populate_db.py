from langchain_community.document_loaders import DirectoryLoader, UnstructuredMarkdownLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain_community.vectorstores import Chroma
from llama_parse import LlamaParse

from os import listdir
from os.path import isfile, join
from embedding_function import get_embedding_function

import os
import shutil

DATA_PATH = './data'
CHROMA_PATH = './chroma'
MD_PATH = './markdown'
openai_api_key = 'sk-proj-************************************************'
llamaparse_api_key = 'llx-************************************************'

def main():
    print('Beginning database population')

    print('\n>> Parsing PDFs <<')
    llama_parse_md()

    print('\n>> Ingesting documents <<')
    documents = load_documents()
    chunks = split_text(documents)

    print('\n>> Storing chunked documents <<')
    save_to_chroma(chunks)

    print('\n>> Clearing temporary .md files <<')
    clear_md()

    print(f'\nSuccessfully stored {len(documents)} PDFs in database')


def llama_parse_md():
    # Set up the parser for PDF files
    parser = LlamaParse(
        api_key=llamaparse_api_key,
        result_type='markdown',
        verbose=True
    )

    # Create a list of all PDF files in DATA_PATH
    files = [join(DATA_PATH, file) for file in listdir(DATA_PATH) if isfile(join(DATA_PATH, file))]
    
    # Convert each PDF into a markdown file using LlamaParse
    for file in files:
        base_name = os.path.basename(file)
        file_name, _ = os.path.splitext(base_name)

        while True:
            pages = parser.load_data(file)
            if pages != []:
                break
        with open(f'./markdown/{file_name}.md', 'w', encoding='utf-8') as archive:
            for page in pages:
                archive.write(page.text)


def load_documents():
    loader = DirectoryLoader(MD_PATH, glob='*.md', silent_errors=True)
    documents = loader.load()
    return documents


def split_text(documents: list[Document]):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
        length_function=len,
        add_start_index=True,
    )
    chunks = text_splitter.split_documents(documents)
    print(f'Split {len(documents)} documents into {len(chunks)} chunks.')

    #document = chunks[10]
    #print(document.page_content)
    #print(document.metadata)

    return chunks


def save_to_chroma(chunks: list[Document]):
    # Clear out the current database
    print('Clearing current database')
    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH)

    # Create a new database from the documents
    db = Chroma(
        embedding_function=get_embedding_function(), 
        persist_directory=CHROMA_PATH
    )

    # Get a list of chunk IDs
    print('Calculating chunk IDs')
    chunk_ids = [chunk.metadata['id'] for chunk in calculate_chunk_ids(chunks)]

    # Add chunked documents and IDs to database
    print('adding chunks')
    db.add_documents(chunks, ids=chunk_ids)
    print(f'Saved {len(chunks)} chunks to {CHROMA_PATH}.')


def clear_md():
    files = [join(MD_PATH, file) for file in listdir(MD_PATH) if isfile(join(MD_PATH, file))]
    for file in files:
        if os.path.exists(file):
            os.remove(file)
    print(f'Removed {len(files)} files from {MD_PATH}')


def calculate_chunk_ids(chunks):

    # This will create IDs like "data/monopoly.pdf:6:2"
    # Page Source : Page Number : Chunk Index

    last_page_id = None
    current_chunk_index = 0

    for chunk in chunks:
        source = chunk.metadata.get("source")
        page = chunk.metadata.get("page")
        current_page_id = f"{source}:{page}"

        # If the page ID is the same as the last one, increment the index.
        if current_page_id == last_page_id:
            current_chunk_index += 1
        else:
            current_chunk_index = 0

        # Calculate the chunk ID.
        chunk_id = f"{current_page_id}:{current_chunk_index}"
        last_page_id = current_page_id

        # Add it to the page meta-data.
        chunk.metadata["id"] = chunk_id

    return chunks


if __name__ == "__main__":
    main()