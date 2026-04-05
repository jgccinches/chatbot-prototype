from langchain_community.vectorstores.chroma import Chroma
from llama_parse import LlamaParse
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings.ollama import OllamaEmbeddings
#from llama_index.core import SimpleDirectoryReader
from os import listdir
from os.path import isfile, join

def main():
    print("Code running")    

    # Set up the parser, file extractor, text splitter, and embedding function
    parser = LlamaParse(
        api_key="***-************************************************",
        result_type="markdown",
        verbose=True
    )
    file_extractor = {".pdf": parser}
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    embedding_function = OllamaEmbeddings(model="mxbai-embed-large")

    # Load and split the PDFs
    #docs  = SimpleDirectoryReader(
    #    input_dir="./data",
    #    file_extractor=file_extractor
    #).load_data()
    pdf_path = "./data"
    pdfs = [join(pdf_path, file) for file in listdir(pdf_path) if isfile(join(pdf_path, file))]
    docs = parser.load_data(pdfs)
    chunks = text_splitter.split_documents(docs)

    # Generate IDs for all the chunks
    chunks_with_ids = generate_chunk_ids(chunks)

    # Load the existing database and get the IDs of all existing chunks
    db = Chroma(
        persist_directory="./data/chroma",
        embedding_function=embedding_function
    )
    existing_chunks = db.get(include=[]) # returns only the IDs and no other metadata
    existing_ids = set(existing_chunks["ids"])
    print(f"Number of existing documents: {len(existing_ids)}")

    # Identify a chunk as new if it does not exist in the current database
    new_chunks = []
    for chunk in chunks_with_ids:
        if chunk.metadata["id"] not in existing_ids:
            new_chunks.append(chunk)
    
    # If there are new chunks, add them to the database
    if len(new_chunks):
        print(f"Adding {len(new_chunks)} new documents.")
        new_chunk_ids = [chunk.metadata["id"] for chunk in new_chunks]
        db.add_documents(new_chunks, ids=new_chunk_ids)
    else:
        print("No new documents to add.")

def generate_chunk_ids(chunks):
    # Creates IDs in the following format:
    # <Page Source>:<Page #>:<Chunk Index>

    last_page_id = None
    current_chunk_index = 0

    # Iterates over all chunks created by the text splitter
    for chunk in chunks:
        # Retrieve the source file and page number of each chunk to generate a page ID
        source = chunk.metadata.get("source")
        page = chunk.metadata.get("page")
        current_page_id = f"{source}:{page}"

        # If the current chunk has the same page ID as the last chunk, increment the chunk index
        if current_page_id == last_page_id:
            current_chunk_index += 1
        else:
            current_chunk_index = 0
        
        # Generate an ID for the current chunk and add it to the chunk's metadata
        chunk_id = f"{current_page_id}:{current_chunk_index}"
        chunk.metadata["id"] = chunk_id

        # Update the page ID
        last_page_id = current_page_id
    
    return chunks

if __name__ == "__main__":
    main()