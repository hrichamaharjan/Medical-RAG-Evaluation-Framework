# Enterprise LLM Architecture for Automated Corporate Compliance Audits via RAG

## Project Overview
This project builds an automated, local Retrieval-Augmented Generation (RAG) pipeline designed to optimize corporate compliance auditing. Manual regulatory auditing is a massive financial and operational bottleneck for modern enterprises. This software application automates the scanning of unstructured compliance texts (PDFs, contracts, policy briefs) and flags structural violations or compliance risks instantly.

## Core Architecture
The system operates across a 3-layer applied data science framework:
1. **Data Ingestion & Chunking:** Parsing unstructured PDFs and recursively segmenting text to preserve semantic and sentence boundaries.
2. **Vector Space Mapping (PyTorch):** Converting text segments into dense vector coordinates using open-source embedding models running on a local PyTorch engine.
3. **Contextual Retrieval & Generation:** Indexing vectors inside a local vector database (ChromaDB) and routing retrieved segments through an open-source Transformer model (Meta Llama 3) to generate fact-verified audit reports.

## Technical Stack
* **Underlying Engine:** PyTorch
* **LLM & Transformers Framework:** Hugging Face 
* **Pipeline Orchestration:** LangChain / LlamaIndex
* **Vector Database:** ChromaDB / FAISS
* **Interface Dashboard:** Streamlit
* **Core Language:** Python 3.10+

## Active Codebase & Modules
* `data_ingest.py`: Handles recursive text parsing and semantic chunking layouts. *(Active)*
* `requirements.txt`: Maps structural software dependencies. *(Active)*
