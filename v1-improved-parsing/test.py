import os

DATA_PATH = './data'
CHROMA_PATH = './chroma'
MD_PATH = './markdown'
openai_api_key = 'sk-proj-************************************************'
llamaparse_api_key = 'llx-************************************************'

os.environ['LANGCHAIN_PROJECT'] = 'tester'
os.environ['LANGCHAIN_TRACING_V2'] = 'true'
os.environ['LANGCHAIN_ENDPOINT'] = 'https://api.smith.langchain.com'
os.environ['LANGCHAIN_API_KEY'] = 'lsv2_pt_*******************************************'

def main():
    # Invoke a chain using both from_template and from_messages to tell the difference
    
    x  = 1

if __name__ == "__main__":
    main()