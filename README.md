# Insight Engine

A RAG-powered document Q&A system that lets you upload PDFs and ask questions with AI-generated answers and source citations.


## Features

- **Multi-document support** - Upload and query multiple PDFs at once
- **Conversation memory** - Ask follow-up questions naturally
- **Source citations** - See which document and page each answer comes from
- **Semantic search** - Find relevant information using AI embeddings

## Tech Stack

- Python, LangChain, OpenAI GPT-3.5/4
- ChromaDB (vector database)
- Streamlit (web interface)
- PyPDF (document processing)

## Setup

1. Clone this repo
```bash
git clone https://github.com/chriscod3/insight-engine.git
cd insight-engine
```

2. Create environment and install dependencies
```bash
conda create -n rag-doc-qa python=3.12 -y
conda activate rag-doc-qa
pip install -r requirements.txt
```

3. Add your OpenAI API key to `.env` file
```
OPENAI_API_KEY=your-key-here
```

4. Run the app
```bash
python -m streamlit run app.py
```

## How It Works

1. Upload PDF documents
2. Click "Process Documents" to create embeddings
3. Ask questions in natural language
4. Get answers with source citations




## Author

Chris A- [GitHub](https://github.com/chriscod3) | [LinkedIn](https://linkedin.com/in/chriscod3s)