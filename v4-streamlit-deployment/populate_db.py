from langchain_community.document_loaders import DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

MD_PATH = './md'


def load_documents():
    loader = DirectoryLoader(MD_PATH, glob='*.md', silent_errors=True)
    documents = loader.load()
    return documents


def split_text(documents: list[Document]):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        length_function=len,
    )
    chunks = text_splitter.split_documents(documents)
    print(f'Split {len(documents)} documents into {len(chunks)} chunks.')

    return chunks


def calculate_chunk_ids(chunks):

    # This will create IDs like "monopoly:2"
    # Page Source : Chunk Index

    previous_source = None

    for chunk in chunks:
        # Isolate the file name
        source = (chunk.metadata.get('source'))[9:-3]

        # If the current and previous chunk have the same source, increment the index by 1
        if source == previous_source:
            i +=1
        else:
            i = 1
        
        chunk_id = f"{source}:{i}"
        chunk.metadata['id'] = chunk_id
        previous_source = source

    return chunks