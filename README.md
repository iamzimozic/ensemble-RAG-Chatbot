# Ensemble RAG Chatbot

A modular Retrieval-Augmented Generation (RAG) system with specialized models for different tasks, built with LangChain and Google Gemini.

## Features

### Knowledge Base
- **Multi-source ingestion**: PDFs, text files, and web URLs
- **Vector database**: FAISS with Google Gemini embeddings
- **Chunking strategies**: Recursive (sliding window) and semantic chunking
- **Hybrid retrieval**: BM25 + dense retrieval fusion

### Specialized Models
- **Summarization Model**: Condenses content into structured summaries
- **Context Retention Model**: Tracks dialogue history and injects relevant past turns
- **Question Answering Model**: Retrieves facts from knowledge base
- **Fact Verification Model**: Cross-checks answers for accuracy
- **Paraphrasing/Stylistic Model**: Reformats responses for different tones

### Orchestration
- **Static routing**: Fixed per task mode selection
- **Dynamic routing**: LLM-based mode decision
- **Latency tracking**: Response time measurement
- **Module transparency**: Shows which models were used

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd "Ensemble RAG Chatbot"
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up environment variables:
Create a `.env` file in the project root:
```env
GOOGLE_API_KEY=your_gemini_api_key_here
LLM_MODEL=gemini-2.5-flash  # Optional, defaults to gemini-2.5-flash
```

## Usage

### Command Line Interface

#### Ingest Documents
```bash
# Ingest PDFs and URLs
python app.py ingest --files document1.pdf document2.pdf --urls https://example.com --persist faiss_index

# Use semantic chunking
python app.py ingest --files report.pdf --chunking semantic --persist faiss_index
```

#### Run Queries
```bash
# Question answering
python app.py run --mode qa --query "What did the CEO say about revenue in 2023?" --index faiss_index

# Summarization
python app.py run --mode summarize --query "Summarize this report content..." --length detailed

# Fact verification
python app.py run --mode verify --query "What are the key findings?" --index faiss_index

# Paraphrasing
python app.py run --mode paraphrase --query "Rewrite this in a friendly tone" --style casual

# Dynamic routing (LLM decides mode)
python app.py run --query "Summarize this document" --dynamic-router

# Advanced retrieval options
python app.py run --mode qa --query "Your question" --index faiss_index --k 10 --hybrid
```

### Streamlit Web Interface

Launch the web interface:
```bash
streamlit run streamlit_app.py
```

Features:
- Upload PDF files directly
- Configure parameters (chunking, top-k, hybrid retrieval, etc.)
- Interactive chat with mode selection
- View conversation history
- Real-time parameter adjustment

## Configuration Options

### Embeddings
- **Model**: Google Gemini `text-embedding-004` (default)
- **Backend**: Google Generative AI only

### Chunking Strategies
- **Recursive**: Sliding window with configurable overlap
- **Semantic**: Meaning-aware segmentation using embeddings

### Retrieval Parameters
- **Top-k**: Number of documents to retrieve (default: 4)
- **Hybrid**: BM25 + dense retrieval fusion
- **Length control**: Short, medium, detailed responses

### Response Modes
- **summarize**: Condense content into summaries
- **qa**: Answer questions from knowledge base
- **verify**: Answer + fact verification
- **paraphrase**: Rewrite in different styles (formal, casual, bullet points)

## Project Structure

```
Ensemble RAG Chatbot/
├── app.py                 # CLI interface
├── streamlit_app.py       # Web interface
├── orchestrator.py        # Main coordination logic
├── ingestion.py           # Document ingestion pipeline
├── qa_retriever.py        # Question answering with retrieval
├── summarization_module.py # Content summarization
├── fact_checker.py        # Fact verification
├── style_reformatter.py   # Text paraphrasing
├── context_tracker.py     # Dialogue history management
├── requirements.txt       # Dependencies
└── README.md             # This file
```

## API Reference

### Orchestrator
Main class that coordinates all modules.

```python
from orchestrator import Orchestrator

# Initialize
orch = Orchestrator(
    index_path="faiss_index",  # Optional existing index
    k=4,                       # Top-k retrieval
    hybrid=False,              # Enable hybrid retrieval
    dynamic_router=False       # Enable LLM-based routing
)

# Ingest documents
n_chunks = orch.ingest(
    file_paths=["doc1.pdf", "doc2.txt"],
    urls=["https://example.com"],
    persist_path="faiss_index"
)

# Run queries
result = orch.run(
    mode="qa",                 # or None for dynamic routing
    query="Your question",
    length="medium",           # short, medium, detailed
    style="formal"             # for paraphrase mode
)
```

### Individual Modules

#### Ingestion Pipeline
```python
from ingestion import IngestionPipeline

pipeline = IngestionPipeline(
    chunking_strategy="recursive",  # or "semantic"
    chunk_size=800,
    chunk_overlap=160
)

store, n_chunks = pipeline.ingest(
    file_paths=["doc.pdf"],
    persist_path="index"
)
```

#### QA Retriever
```python
from qa_retriever import QARetriever

retriever = QARetriever(
    vector_store=faiss_store,
    llm_runnable=llm,
    k=4,
    hybrid=True
)

answer = retriever.answer("Your question", length="detailed")
```

## Examples

### Basic Workflow
1. **Ingest documents**:
   ```bash
   python app.py ingest --files annual_report.pdf --persist my_index
   ```

2. **Ask questions**:
   ```bash
   python app.py run --mode qa --query "What was the revenue growth?" --index my_index
   ```

3. **Verify facts**:
   ```bash
   python app.py run --mode verify --query "Revenue increased by 15%" --index my_index
   ```

### Advanced Usage
```bash
# Use semantic chunking with hybrid retrieval
python app.py ingest --files report.pdf --chunking semantic --persist semantic_index
python app.py run --mode qa --query "Key findings?" --index semantic_index --k 10 --hybrid

# Dynamic routing with detailed responses
python app.py run --query "Summarize the main points" --dynamic-router --length detailed
```

## Troubleshooting

### Common Issues

1. **API Key Error**:
   - Ensure `GOOGLE_API_KEY` is set in `.env` file
   - Verify the API key is valid and has proper permissions

2. **Model Not Found**:
   - Check that `gemini-2.5-flash` is available in your region
   - Try `gemini-1.5-flash` as fallback

3. **Memory Issues**:
   - Reduce `chunk_size` for large documents
   - Use `k` parameter to limit retrieval results

4. **Import Errors**:
   - Ensure all dependencies are installed: `pip install -r requirements.txt`
   - Check Python version compatibility (3.8+)

### Performance Tips

- Use semantic chunking for better context preservation
- Enable hybrid retrieval for improved accuracy
- Adjust `k` parameter based on document size and query complexity
- Use dynamic routing for automatic mode selection

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Built with [LangChain](https://langchain.com/)
- Powered by [Google Gemini](https://ai.google.dev/)
- Vector storage with [FAISS](https://faiss.ai/)
- UI with [Streamlit](https://streamlit.io/)
