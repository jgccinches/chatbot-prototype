import chromadb
from llama_parse import LlamaParse
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core import Settings
from llama_index.embeddings.ollama import OllamaEmbedding
from os import listdir
from os.path import isfile, join
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import VectorStoreIndex, StorageContext

def main():
    # Use LlamaParse to properly read PDFs via a parser
    parser = LlamaParse(
        api_key="llx-************************************************",
        result_type="markdown",
        verbose=True
    )

    # Globally customize how the documents will be transformed
    Settings.text_splitter = SentenceSplitter(chunk_size=512, chunk_overlap=10)
    Settings.embed_model = OllamaEmbedding(model_name="mxbai-embed-large")

    # Load the documents from the specified folder using the parser
    pdf_path = "./data"
    pdfs = [join(pdf_path, file) for file in listdir(pdf_path) if isfile(join(pdf_path, file))]
    documents = parser.load_data(pdfs)

    # Setup the database
    db = chromadb.PersistentClient(path="./chroma")
    chroma_collection = db.get_or_create_collection("pdf_data")
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # Transform the documents using the previous settings and save them to a specific index
    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context
    )

if __name__ == "__main__":
    main()