# rag_split.py 

import os 
from langchain_text_splitters import RecursiveCharacterTextSplitter 
from langchain_community.document_loaders import PyPDFLoader 
from langchain.schema import Document 
from typing import List 
  

class DocumentProcessor: 
    """Processes PDF documents: loading, splitting, and preparing for vector storage.""" 
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200): 
        self.chunk_size = chunk_size 
        self.chunk_overlap = chunk_overlap 
        self.text_splitter = RecursiveCharacterTextSplitter( 
            chunk_size=chunk_size,  
            chunk_overlap=chunk_overlap 
        ) 

    def load_and_split_pdf(self, pdf_path: str) -> List[Document]: 
        """Load a PDF document and split it into chunks.""" 
        try: 
            loader = PyPDFLoader(pdf_path) 
            docs = loader.load() 
            chunks = self.text_splitter.split_documents(docs) 
            print(f"{os.path.basename(pdf_path)} split into {len(chunks)} chunks") 
            return chunks 
        except Exception as e: 
            print(f"Error processing {pdf_path}: {e}") 
            raise 

     

    def load_and_split_all_pdfs(self, data_folder: str = "./data") -> List[Document]: 
        """Load and split all PDF files in the specified directory.""" 
        all_chunks = [] 
        for filename in os.listdir(data_folder): 
            if filename.lower().endswith(".pdf"): 
                pdf_path = os.path.join(data_folder, filename) 
                chunks = self.load_and_split_pdf(pdf_path) 
                all_chunks.extend(chunks) 
        print(f"Total chunks from all PDFs: {len(all_chunks)}") 
        return all_chunks 

 