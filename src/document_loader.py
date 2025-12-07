from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import os

class DocumentLoader:
    """Handles loading and chunking PDF documents"""
    
    def __init__(self, chunk_size=1000, chunk_overlap=200):
        """
        Initialize the document loader
        
        Args:
            chunk_size: Size of each text chunk
            chunk_overlap: Overlap between chunks for context preservation
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )
    
    def load_pdf(self, file_path):
        """
        Load a PDF file and extract text
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            List of Document objects with page content and metadata
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"PDF file not found: {file_path}")
        
        print(f"📄 Loading PDF: {file_path}")
        
        # Read PDF
        reader = PdfReader(file_path)
        documents = []
        
        # Extract text from each page
        for page_num, page in enumerate(reader.pages):
            text = page.extract_text()
            if text.strip():  # Only add non-empty pages
                doc = Document(
                    page_content=text,
                    metadata={
                        "source": file_path,
                        "page": page_num + 1,
                        "total_pages": len(reader.pages)
                    }
                )
                documents.append(doc)
        
        print(f"✓ Extracted {len(documents)} pages")
        return documents
    
    def chunk_documents(self, documents):
        """
        Split documents into smaller chunks for better retrieval
        
        Args:
            documents: List of Document objects
            
        Returns:
            List of chunked Document objects
        """
        print(f"✂️  Splitting into chunks (size={self.chunk_size}, overlap={self.chunk_overlap})")
        
        chunks = self.text_splitter.split_documents(documents)
        
        print(f"✓ Created {len(chunks)} chunks")
        return chunks
    
    def load_and_chunk(self, file_path):
        """
        Convenience method to load and chunk in one step
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            List of chunked Document objects
        """
        documents = self.load_pdf(file_path)
        chunks = self.chunk_documents(documents)
        return chunks


# Test the loader if run directly
if __name__ == "__main__":
    loader = DocumentLoader()
    
    # Test with sample PDF
    pdf_path = "data/sample.pdf"
    
    if os.path.exists(pdf_path):
        chunks = loader.load_and_chunk(pdf_path)
        
        print("\n" + "="*50)
        print("SAMPLE CHUNK:")
        print("="*50)
        print(f"Content: {chunks[0].page_content[:200]}...")
        print(f"Metadata: {chunks[0].metadata}")
    else:
        print(f"⚠️  Please add a PDF file to: {pdf_path}")