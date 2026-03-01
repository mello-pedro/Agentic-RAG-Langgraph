# Agentic RAG with LangGraph 🤖

This repository contains a structured application of a Retrieval-Augmented Generation (RAG) using an agent-based architecture through **LangGraph**. The project allows the ingestion of PDF documents into a local vector database (ChromaDB) and interfaces through Command Line Interface (CLI) or a Streamlit frontend.

The Groq API is used here for models, due to the generous free tier offered by the provider, without the need for a credit card or buying credits for testing.

## System Architecture and Decisions

The focus of this application is to be modular, following software engineering best practices while preserving the conceptual simplicity of an intelligent assistant.

### 1. LangGraph and Agent Flow
The main flow is orchestrated through the LangGraph `StateGraph`, which manages the state of the messages (`MessagesState`) and allows dynamic and cyclic reactions from the assistant. The architecture comprises two main "Nodes" and conditional routing:
- **Assistant Node (`assistant`)**: Encapsulates the LLM to which the `retriever` tool has been previously attached (`bind_tools`). The model autonomously decides whether to query the document based on the user's question or answer directly.
- **Tool Node (`tools`)**: When the assistant invokes the search tool, this node executes the vector search in ChromaDB and appends the extracted results back to the conversation state. The graph always routes back to the `assistant` to consolidate the final response.
- **Conditional Routing**: We use `tools_condition` to dynamically evaluate after each assistant execution: if no tool is triggered, it finishes (`END`); otherwise, it sends to the search tool (`tools`).

### 2. The Dynamic Retriever Tool
The `retrieve_tool` tool acts as a bridge for the assistant to access its "long-term memory" (Vector Store).
- The current configuration returns the **3 most relevant chunks (`k=3`)** in each search (`vector_store.as_retriever(search_kwargs={"k": 3})`).
- **Restricted Behavior (Groundedness):** The tool description (which acts as a system prompt for when to use it) explicitly instructs the model to answer based *only* on this data source, return "I dont know" if the information is not in the document, and always cite the exact textual source to prove the origin of the facts.

### 3. Ingestion and Embeddings Parameters
To ensure an optimized balance between context precision and speed, the processed PDF documents (via `PyPDFLoader`) go through the following cutting metrics (`RecursiveCharacterTextSplitter`):
- **Chunk Size**: `1000` characters per block. Sufficient to cover robust contexts per paragraph.
- **Chunk Overlap**: `200` characters. Avoids the loss of semantic dependencies when "cutting" sentences in half.

The *Embeddings* model used to convert text into vectors runs purely offline/locally using HuggingFace:
- **Model**: `sentence-transformers/paraphrase-multilingual-mpnet-base-v2`, with strong viability for Portuguese and multiple languages.

### 4. Core Intelligence (LLM)
The extraction brain is routed through the fast API provider Groq:
- **Default Model**: `openai/gpt-oss-20b` (configurable via environment variable `LLM_MODEL`). 
- **Temperature**: `0.1`, aiming to minimize mathematical hallucinations and invented answers, forcing a deterministic behavior for the RAG.

---

## How to Run the Repository

### Preamble: Environment Variables
Rename or copy the template to your active variables:
```bash
cp .env.example .env
```
Open the generated `.env` and place your Groq Key (`GROQ_API_KEY`).

### Method 1: Locally via Python Venv

1. **Create the virtual environment and install dependencies**:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. **Run Graphical Interface (Streamlit)**:
```bash
streamlit run app.py
```

3. **Run via Command Line Interface (CLI)**:
Document Ingestion: `python main.py --ingest /path/to/doc.pdf`
Ask a question: `python main.py --query "What is the main idea of the document?"`


### Method 2: Via Docker and Docker Compose (Isolated Production)
The application has simplified Docker packaging through a `.dockerignore`, `Dockerfile` (distribution `python:3.10-slim` for less weight), and `docker-compose.yml`.

1. **Build the image bounding to local volumes**:
```bash
docker-compose build
```

2. **Inject PDFs and run queries through the Container SDK via Docker Compose**:
The default `entrypoint` structure in Docker prioritizes the CLI:
```bash
# For Ingestion
docker-compose run app --ingest /app/YOUR_FILE_IN_LOCAL_DIRECTORY.pdf

# For Query
docker-compose run app --query "What is the average age of the quota holders according to the text?"
```

*(Optional: If you want to run the Streamlit Frontend using Docker Compose, execute by overwriting the entry point)*:
```bash
docker-compose run --service-ports --entrypoint "streamlit run app.py --server.address 0.0.0.0" app
```
*(Note: remember to expose ports 8501 in `docker-compose.yml` if you want to fully adopt Streamlit via Docker)*.

---

## Future Improvements and Next Steps

This repository serves as a robust initial base. To evolve this application for more complex enterprise scenarios, the following improvements should be planned and implemented:

- **Advanced Chunking Strategy**: Adopt semantic text splitting methods (Semantic Chunking) instead of just character counting, better preserving the context of tables, lists, and complex sections.
- **Retrieval Strategy**: Implement techniques such as *Multi-Query Retrieval*, *Parent Document Retriever*, or *HyDE* (Hypothetical Document Embeddings) to increase search precision, as well as adding a Reranking system (e.g., Cohere Rerank) to the retrieved chunks.
- **Agent Workflow Refinement**: Expand the LangGraph `StateGraph` to include hallucination validation nodes (Self-Correction), intent routers (Fallback Nodes), and multiple *tools* (e.g., web search, calculators, or querying SQL databases).
- **Use of Local SLMs**: When in production, use local SLMs to reduce costs and increase privacy. For this purpose, the use of VLLM is recommended.
- **Replacement of the Ingestion model**: Replace `PyPDFLoader` with OCR tools or more advanced parsing frameworks (like LlamaIndex's LlamaParse) for reliable extraction of complex PDFs containing images and exotic formatting.
- **Docker Multi-Stage Build**: Optimize the `Dockerfile` with multiple stages (separate build and runtime) to reduce the attack surface and final image size in production.
- **Resilient Frontend**: Add persistent session control, user authentication, precise visual feedback for streaming answers (token by token), and database history of user evaluations.
