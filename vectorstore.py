# vectorstore.py 

from langchain_community.vectorstores import Chroma 
from langchain.schema import Document 
from langchain_huggingface import HuggingFaceEmbeddings 
from typing import List 


class VectorStoreManager: 
    """Manages the vector store for document storage and retrieval.""" 
    def __init__(self, persist_directory: str = "chroma_db"): 
        self.persist_directory = persist_directory 
        self.vector_store = None 

    def create_vector_store(self, chunks: List[Document], embeddings_model: HuggingFaceEmbeddings) -> Chroma: 
        """Create a new vector store from document chunks.""" 
        self.vector_store = Chroma.from_documents( 
            documents=chunks, 
            embedding=embeddings_model, 
            persist_directory=self.persist_directory 
        ) 
        self.vector_store.persist() 
        print("Vector store created and persisted") 
        return self.vector_store 

    def load_vector_store(self, embeddings_model: HuggingFaceEmbeddings) -> Chroma: 
        """Load an existing vector store from disk.""" 
        self.vector_store = Chroma( 
            persist_directory=self.persist_directory, 
            embedding_function=embeddings_model 
        ) 
        print("Vector store loaded from disk") 
        return self.vector_store 