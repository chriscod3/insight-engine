from langchain_openai import ChatOpenAI
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate
import os
from dotenv import load_dotenv

load_dotenv()

class RAGEngine:
    """The main RAG engine with conversation memory"""
    
    def __init__(self, vectorstore, model_name="gpt-3.5-turbo", temperature=0):
        """
        Initialize the RAG engine with memory
        
        Args:
            vectorstore: Chroma vector store object
            model_name: OpenAI model to use
            temperature: Model temperature (0 = deterministic)
        """
        self.vectorstore = vectorstore
        
        # Initialize LLM
        self.llm = ChatOpenAI(
            model=model_name,
            temperature=temperature,
            openai_api_key=os.getenv("OPENAI_API_KEY")
        )
        
        # Initialize conversation memory
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
            output_key="answer"
        )
        
        # Create custom prompt for conversational context
        self.prompt_template = """You are a helpful AI assistant that answers questions based on the provided context and conversation history.

Use the following pieces of context and the conversation history to answer the question at the end.
If you don't know the answer based on the context, just say that you don't know - don't try to make up an answer.
Always cite which source document (filename and page number) your answer comes from.

If the user asks a follow-up question like "tell me more" or "what about that", use the conversation history to understand what they're referring to.

Context from documents:
{context}

Question: {question}

Helpful Answer with Citations:"""

        # Create conversational retrieval chain
        self.qa_chain = ConversationalRetrievalChain.from_llm(
            llm=self.llm,
            retriever=self.vectorstore.as_retriever(search_kwargs={"k": 4}),
            memory=self.memory,
            return_source_documents=True,
            verbose=False,
            combine_docs_chain_kwargs={
                "prompt": PromptTemplate(
                    template=self.prompt_template,
                    input_variables=["context", "question"]
                )
            }
        )
        
        print("✓ RAG Engine initialized with conversation memory")
        print(f"  Model: {model_name}")
        print(f"  Temperature: {temperature}")
    
    def query(self, question):
        """
        Query the RAG system with conversation memory
        
        Args:
            question: User's question string
            
        Returns:
            Dictionary with 'answer' and 'sources'
        """
        print(f"\n❓ Question: {question}")
        print("🤔 Thinking...")
        
        # Get response with conversation history
        result = self.qa_chain({"question": question})
        
        answer = result["answer"]
        source_docs = result["source_documents"]
        
        # Extract source information
        sources = []
        for doc in source_docs:
            source_info = {
                "page": doc.metadata.get("page", "Unknown"),
                "content_preview": doc.page_content[:150] + "...",
                "source_file": os.path.basename(doc.metadata.get("source", "Unknown"))
            }
            sources.append(source_info)
        
        print(f"✓ Answer generated with {len(sources)} source references")
        
        return {
            "answer": answer,
            "sources": sources
        }
    
    def get_conversation_history(self):
        """
        Get the current conversation history
        
        Returns:
            List of conversation messages
        """
        return self.memory.chat_memory.messages
    
    def clear_memory(self):
        """Clear conversation memory"""
        self.memory.clear()
        print("✓ Conversation memory cleared")
    
    def query_with_display(self, question):
        """
        Query and display results nicely
        
        Args:
            question: User's question string
        """
        result = self.query(question)
        
        print("\n" + "="*70)
        print("ANSWER:")
        print("="*70)
        print(result["answer"])
        
        print("\n" + "="*70)
        print("SOURCES:")
        print("="*70)
        for i, source in enumerate(result["sources"], 1):
            print(f"\n[{i}] {source['source_file']} - Page {source['page']}")
            print(f"    {source['content_preview']}")
        
        return result


# Test the RAG engine if run directly
if __name__ == "__main__":
    from document_loader import DocumentLoader
    from vector_store import VectorStoreManager
    
    print("🚀 Testing RAG Engine with Conversation Memory\n")
    
    # Load document and create vector store
    loader = DocumentLoader()
    chunks = loader.load_and_chunk("data/sample.pdf")
    
    vs_manager = VectorStoreManager()
    vectorstore = vs_manager.load_vector_store()
    
    if vectorstore is None:
        vectorstore = vs_manager.create_vector_store(chunks)
    
    # Initialize RAG engine
    rag = RAGEngine(vectorstore)
    
    # Test conversation with follow-ups
    print("\n" + "🔹"*35)
    rag.query_with_display("What is the Transformer model?")
    
    print("\n" + "🔹"*35)
    rag.query_with_display("Tell me more about how it works")
    
    print("\n" + "🔹"*35)
    rag.query_with_display("What are its advantages?")