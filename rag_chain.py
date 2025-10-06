# rag_chain.py 
from langchain_ollama import ChatOllama 
from langchain_core.prompts import ChatPromptTemplate 
from langchain_core.runnables import RunnablePassthrough 
from langchain_core.output_parsers import StrOutputParser 
from langchain_community.vectorstores import Chroma 
from typing import Optional 
 

class RAGChain: 
    """Builds and manages the RAG question-answering chain.""" 
    def __init__(self, vector_store: Chroma, llm_model: str = "qwen2.5:3b-instruct", context_window: int = 4096): 
        self.vector_store = vector_store 
        self.llm_model = llm_model 
        self.context_window = context_window 
        self.chain = None 

    def build_chain(self): 
        """Build the RAG chain for question answering.""" 
        llm = ChatOllama(model=self.llm_model, num_ctx=self.context_window) 
        retriever = self.vector_store.as_retriever( 
            search_type="similarity",  
            search_kwargs={"k": 3} 

        ) 
        template = """Answer the question based ONLY on the following context: 
{context} 
Question: {question} 
""" 
        prompt = ChatPromptTemplate.from_template(template) 
        self.chain = ( 
            {"context": retriever, "question": RunnablePassthrough()}  
            | prompt  
            | llm  
            | StrOutputParser() 
        ) 
        return self.chain 

    def query(self, question: str) -> str: 
        """Query the RAG chain with a question.""" 
        if not self.chain: 
            self.build_chain() 
  
        print(f"Question: {question}") 
        answer = self.chain.invoke(question) 
        print(f"Answer: {answer}") 
        return answer 