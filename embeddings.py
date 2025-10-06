# embeddings.py 

from langchain_huggingface import HuggingFaceEmbeddings 

class EmbeddingsManager: 
    """Manages the embeddings model for vector operations.""" 
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"): 
        self.model_name = model_name 
        self.embeddings = None 

    def initialize_embeddings(self) -> HuggingFaceEmbeddings: 
        """Initialize and return the embeddings model.""" 
        return self.embeddings 
        self.embeddings = HuggingFaceEmbeddings(model_name=self.model_name) 