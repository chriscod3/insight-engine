import chromadb
from chromadb.config import Settings
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
import os
from dotenv import load_dotenv

load_dotenv()

class VectorStoreManager:
    """Manages the ChromaDB vector store for document embeddings"""
    
    def __init__(self, collection_name="documents", persist_directory="./chroma_db"):
        """
        Initialize the vector store manager
        
        Args:
            collection_name: Name of the ChromaDB collection
            persist_directory: Directory to persist the vector database
        """
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        
        # Initialize OpenAI embeddings
        self.embeddings = OpenAIEmbeddings(
            model="text-embedding-ada-002",
            openai_api_key=os.getenv("OPENAI_API_KEY")
        )
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(path=persist_directory)
        
        print(f"✓ Vector store initialized")
        print(f"  Collection: {collection_name}")
        print(f"  Persist directory: {persist_directory}")
    
    def create_vector_store(self, chunks):
        """
        Create vector store from document chunks
        
        Args:
            chunks: List of Document objects to embed
            
        Returns:
            Chroma vector store object
        """
        print(f"\n🔮 Creating embeddings for {len(chunks)} chunks...")
        print("   (This may take a minute...)")
        
        # Create vector store
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            collection_name=self.collection_name,
            persist_directory=self.persist_directory
        )
        
        print(f"✓ Vector store created with {len(chunks)} embeddings")
        
        return vectorstore
    
    def add_documents(self, vectorstore, chunks):
        """
        Add more documents to existing vector store
        
        Args:
            vectorstore: Existing Chroma vector store
            chunks: List of Document objects to add
            
        Returns:
            Updated vector store
        """
        print(f"\n📚 Adding {len(chunks)} new chunks to vector store...")
        
        vectorstore.add_documents(chunks)
        
        print(f"✓ Added {len(chunks)} chunks to existing collection")
        
        return vectorstore
    
    def load_vector_store(self):
        """
        Load existing vector store from disk
        
        Returns:
            Chroma vector store object or None if doesn't exist
        """
        try:
            vectorstore = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=self.persist_directory
            )
            
            # Check if collection has documents
            collection = self.client.get_collection(self.collection_name)
            count = collection.count()
            
            if count > 0:
                print(f"✓ Loaded existing vector store with {count} embeddings")
                return vectorstore
            else:
                print("⚠️  Vector store exists but is empty")
                return None
                
        except Exception as e:
            print(f"ℹ️  No existing vector store found")
            return None
    
    def get_document_list(self):
        """
        Get list of unique documents in the vector store
        
        Returns:
            List of unique source filenames
        """
        try:
            collection = self.client.get_collection(self.collection_name)
            results = collection.get()
            
            if results and 'metadatas' in results:
                sources = set()
                for metadata in results['metadatas']:
                    if 'source' in metadata:
                        sources.add(os.path.basename(metadata['source']))
                return list(sources)
            return []
        except:
            return []
    
    def similarity_search(self, vectorstore, query, k=4):
        """
        Perform similarity search on the vector store
        
        Args:
            vectorstore: Chroma vector store object
            query: Search query string
            k: Number of results to return
            
        Returns:
            List of Document objects most similar to query
        """
        print(f"\n🔍 Searching for: '{query}'")
        
        results = vectorstore.similarity_search(query, k=k)
        
        print(f"✓ Found {len(results)} relevant chunks")
        
        return results
    
    def delete_collection(self):
        """Delete the current collection"""
        try:
            self.client.delete_collection(self.collection_name)
            print(f"✓ Deleted collection: {self.collection_name}")
        except Exception as e:
            print(f"ℹ️  Collection not found or already deleted")


# Test the vector store if run directly
if __name__ == "__main__":
    from document_loader import DocumentLoader
    
    # Load and chunk a document
    loader = DocumentLoader()
    pdf_path = "data/sample.pdf"
    
    if not os.path.exists(pdf_path):
        print(f"⚠️  Please add a PDF file to: {pdf_path}")
        exit(1)
    
    chunks = loader.load_and_chunk(pdf_path)
    
    # Create vector store
    vs_manager = VectorStoreManager()
    
    # Try to load existing, or create new
    vectorstore = vs_manager.load_vector_store()
    
    if vectorstore is None:
        vectorstore = vs_manager.create_vector_store(chunks)
    
    # Test similarity search
    print("\n" + "="*50)
    print("TESTING SIMILARITY SEARCH")
    print("="*50)
    
    test_query = "What is attention mechanism?"
    results = vs_manager.similarity_search(vectorstore, test_query, k=3)
    
    print("\nTop Result:")
    print("-" * 50)
    print(f"Content: {results[0].page_content[:300]}...")
    print(f"Source: Page {results[0].metadata['page']}")