import streamlit as st
import os
from src.document_loader import DocumentLoader
from src.vector_store import VectorStoreManager
from src.rag_engine import RAGEngine

# Page configuration
st.set_page_config(
    page_title="Insight Engine",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&display=swap');
    
    * {
        font-family: 'Space Grotesk', 'SF Pro Display', -apple-system, sans-serif;
    }
    
    .main {
        background-color: #0d1117;
    }
    
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    
    h1 {
        color: #ffffff !important;
        font-weight: 700 !important;
        font-size: 2.8rem !important;
        letter-spacing: -0.02em;
        margin-bottom: 0.3rem !important;
    }
    
    .stSubheader {
        color: #8b949e !important;
        font-size: 1.1rem !important;
        font-weight: 400 !important;
        margin-bottom: 2.5rem !important;
    }
    
    .chat-message {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 1.5rem;
        margin: 1rem 0;
    }
    
    .user-message {
        border-left: 3px solid #58a6ff;
        background: #0d1117;
    }
    
    .assistant-message {
        border-left: 3px solid #7ee787;
    }
    
    .message-label {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-weight: 600;
        margin-bottom: 0.5rem;
        opacity: 0.7;
    }
    
    .message-content {
        color: #c9d1d9;
        font-size: 1rem;
        line-height: 1.6;
    }
    
    .source-card {
        background: #0d1117;
        border: 1px solid #21262d;
        border-radius: 6px;
        padding: 1rem;
        margin: 0.7rem 0;
        transition: border-color 0.2s;
    }
    
    .source-card:hover {
        border-color: #58a6ff;
    }
    
    .source-meta {
        color: #58a6ff;
        font-size: 0.9rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    
    .source-preview {
        color: #8b949e;
        font-size: 0.9rem;
        line-height: 1.5;
        font-style: italic;
    }
    
    /* Document badge */
    .doc-badge {
        display: inline-block;
        background: #21262d;
        color: #7ee787;
        padding: 0.3rem 0.7rem;
        border-radius: 12px;
        font-size: 0.85rem;
        margin: 0.2rem;
        border: 1px solid #30363d;
    }
    
    .stButton>button {
        background-color: #238636;
        color: white;
        border: 1px solid #2ea043;
        border-radius: 6px;
        padding: 0.5rem 1rem;
        font-weight: 500;
        font-size: 0.9rem;
        transition: all 0.15s;
    }
    
    .stButton>button:hover {
        background-color: #2ea043;
        border-color: #3fb950;
    }
    
    div[data-testid="column"]:nth-child(2) .stButton>button {
        background-color: transparent;
        border: 1px solid #30363d;
        color: #c9d1d9;
    }
    
    div[data-testid="column"]:nth-child(2) .stButton>button:hover {
        background-color: #21262d;
        border-color: #58a6ff;
    }
    
    section[data-testid="stSidebar"] {
        background-color: #010409;
        border-right: 1px solid #21262d;
    }
    
    section[data-testid="stSidebar"] h2, 
    section[data-testid="stSidebar"] h3 {
        color: #c9d1d9 !important;
        font-size: 1.1rem !important;
        font-weight: 600 !important;
    }
    
    .stTextInput input {
        background-color: #0d1117;
        color: #c9d1d9;
        border: 1px solid #30363d;
        border-radius: 6px;
        font-size: 0.95rem;
        padding: 0.6rem 0.8rem;
    }
    
    .stTextInput input:focus {
        border-color: #58a6ff;
        box-shadow: 0 0 0 3px rgba(88, 166, 255, 0.1);
    }
    
    .uploadedFile {
        background-color: #0d1117;
        border: 1px solid #30363d;
        border-radius: 6px;
    }
    
    .stSuccess, .stInfo {
        background-color: #0d1117;
        border: 1px solid #30363d;
        border-left: 3px solid #3fb950;
        color: #c9d1d9;
        border-radius: 6px;
    }
    
    .streamlit-expanderHeader {
        background-color: #0d1117;
        border: 1px solid #21262d;
        border-radius: 6px;
        color: #c9d1d9;
        font-weight: 500;
    }
    
    .streamlit-expanderHeader:hover {
        border-color: #30363d;
    }
    
    hr {
        border: none;
        border-top: 1px solid #21262d;
        margin: 2rem 0;
    }
    
    .element-container {
        margin-bottom: 0.5rem;
    }
    
    p, li, span, label {
        color: #c9d1d9 !important;
    }
    </style>
""", unsafe_allow_html=True)

# Header
st.title("Insight Engine")
st.subheader("Ask questions. Get answers. See sources.")

# Initialize session state
if 'rag_engine' not in st.session_state:
    st.session_state.rag_engine = None
if 'vectorstore' not in st.session_state:
    st.session_state.vectorstore = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'vs_manager' not in st.session_state:
    st.session_state.vs_manager = VectorStoreManager(collection_name="multi_doc_collection")
if 'processed_docs' not in st.session_state:
    st.session_state.processed_docs = []

# Sidebar
with st.sidebar:
    st.header("Documents")
    
    # Show currently loaded documents
    if st.session_state.processed_docs:
        st.markdown("**Loaded Documents:**")
        for doc in st.session_state.processed_docs:
            st.markdown(f'<span class="doc-badge">📄 {doc}</span>', unsafe_allow_html=True)
        st.divider()
    
    # File uploader - allow multiple files
    uploaded_files = st.file_uploader(
        "Upload PDFs (multiple supported)",
        type=['pdf'],
        accept_multiple_files=True,
        help="Upload one or more PDF files"
    )
    
    if uploaded_files:
        os.makedirs("data", exist_ok=True)
        
        # Show uploaded files
        for uploaded_file in uploaded_files:
            file_path = os.path.join("data", uploaded_file.name)
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
        
        st.success(f"✅ {len(uploaded_files)} file(s) ready")
        
        # Process button
        if st.button("Process Documents", use_container_width=True):
            with st.spinner("Processing documents..."):
                try:
                    loader = DocumentLoader(chunk_size=1000, chunk_overlap=200)
                    
                    all_chunks = []
                    new_docs = []
                    
                    # Process each file
                    for uploaded_file in uploaded_files:
                        if uploaded_file.name not in st.session_state.processed_docs:
                            file_path = os.path.join("data", uploaded_file.name)
                            chunks = loader.load_and_chunk(file_path)
                            all_chunks.extend(chunks)
                            new_docs.append(uploaded_file.name)
                    
                    if all_chunks:
                        st.info(f"📚 Processing {len(all_chunks)} chunks from {len(new_docs)} new document(s)")
                        
                        # Create or update vector store
                        if st.session_state.vectorstore is None:
                            # First time - create new
                            st.session_state.vs_manager.delete_collection()
                            vectorstore = st.session_state.vs_manager.create_vector_store(all_chunks)
                            st.session_state.vectorstore = vectorstore
                        else:
                            # Add to existing
                            st.session_state.vectorstore = st.session_state.vs_manager.add_documents(
                                st.session_state.vectorstore, 
                                all_chunks
                            )
                        
                        # Update RAG engine
                        st.session_state.rag_engine = RAGEngine(
                            st.session_state.vectorstore,
                            model_name="gpt-3.5-turbo",
                            temperature=0
                        )
                        
                        # Track processed docs
                        st.session_state.processed_docs.extend(new_docs)
                        
                        st.success(f"✅ Processed {len(new_docs)} document(s)!")
                        st.rerun()
                    else:
                        st.info("All uploaded documents already processed")
                    
                except Exception as e:
                    st.error(f"Error: {str(e)}")
    
    st.divider()
    st.header("Settings")
    
    model_choice = st.selectbox(
        "Model",
        ["gpt-3.5-turbo", "gpt-4"]
    )
    
    num_sources = st.slider(
        "Number of sources",
        min_value=2,
        max_value=8,
        value=4
    )
    
    st.divider()
    
    # Clear all button
    if st.button("Clear All Data", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.processed_docs = []
        st.session_state.rag_engine = None
        st.session_state.vectorstore = None
        st.session_state.vs_manager.delete_collection()
        st.rerun()

# Main content
if st.session_state.rag_engine is None:
    st.markdown("### Get Started")
    st.write("Upload one or more PDF documents using the sidebar to begin asking questions.")
    
    st.markdown("### What This Does")
    st.write("""
    - **Multi-document support**: Upload and query multiple PDFs simultaneously
    - **Semantic search**: Finds relevant information across all documents
    - **Source citations**: Shows which document and page the answer came from
    - **Cross-document analysis**: Compare information between documents
    """)

else:
    st.markdown("### Conversation")
    
    # Show conversation memory status
    if st.session_state.rag_engine:
        history = st.session_state.rag_engine.get_conversation_history()
        if len(history) > 0:
            st.caption(f"💭 Memory: {len(history)} messages in conversation history")
    
    # Display chat history with conversation memory
    for i, chat in enumerate(st.session_state.chat_history):
        # User question
        st.markdown(f"""
        <div class="chat-message user-message">
            <div class="message-label" style="color: #58a6ff;">Question {i+1}</div>
            <div class="message-content">{chat['question']}</div>
        </div>
        """, unsafe_allow_html=True)
        
        # Assistant answer
        st.markdown(f"""
        <div class="chat-message assistant-message">
            <div class="message-label" style="color: #7ee787;">Answer</div>
            <div class="message-content">{chat['answer']}</div>
        </div>
        """, unsafe_allow_html=True)
        
        # Sources with document names
        with st.expander(f"View {len(chat['sources'])} sources"):
            for j, source in enumerate(chat['sources'], 1):
                st.markdown(f"""
                <div class="source-card">
                    <div class="source-meta">Source {j} • {source['source_file']} • Page {source['page']}</div>
                    <div class="source-preview">{source['content_preview']}</div>
                </div>
                """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
    # Question input
    st.markdown("### Ask a Question")
    
    # Show example questions for multi-doc
    if len(st.session_state.processed_docs) > 1:
        st.caption("💡 Try asking: 'Compare the main topics in these documents' or 'What do these papers have in common?'")
    
    question = st.text_input(
        "Type your question",
        placeholder="What information can you find across these documents?",
        label_visibility="collapsed"
    )
    
    col1, col2, col3 = st.columns([1, 1, 5])
    
    with col1:
        ask_button = st.button("Ask", use_container_width=True)
    
    with col2:
        if st.button("Example", use_container_width=True):
            if len(st.session_state.processed_docs) > 1:
                question = "What are the common themes across these documents?"
            else:
                question = "What are the main findings?"
            st.rerun()
    
    if ask_button and question:
        with st.spinner("Searching across documents..."):
            try:
                result = st.session_state.rag_engine.query(question)
                
                st.session_state.chat_history.append({
                    'question': question,
                    'answer': result['answer'],
                    'sources': result['sources']
                })
                
                st.rerun()
                
            except Exception as e:
                st.error(f"Error: {str(e)}")

# Footer
st.divider()
st.markdown("""
<div style='text-align: center; color: #484f58; font-size: 0.85rem;'>
    Multi-Document RAG • LangChain • OpenAI • ChromaDB
</div>
""", unsafe_allow_html=True)