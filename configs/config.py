import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Load environment variables from .env file
load_dotenv()

def get_groq_api_key():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is not set in the environment variables.")
    return api_key

GROQ_API_KEY = get_groq_api_key()
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "longterm_memory_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "example_collection")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-mpnet-base-v2")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")

# Initialize Embeddings Models
# Se usar GPU, alterar model_kwargs para {"device": "cuda"}
embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL,
    model_kwargs={"device": "cpu"}, 
)

# Initialize LLM
# Model from reference, using groq api
llm = ChatGroq(
    model=LLM_MODEL,
    temperature=0.1,
    api_key=GROQ_API_KEY
)

# Initialize Vector Store
vector_store = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=CHROMA_PERSIST_DIR,
)
