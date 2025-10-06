#!/usr/bin/env python3 
""" 
RAG System for PDF Document Processing and Querying 
Integrates document loading, vector storage, and question answering capabilities. 
""" 
  
import os 
from typing import List, Optional 
  
# Import your modular components (adjust names if needed) 
from embeddings import EmbeddingsManager 
from load_s3_docs import S3Downloader 
from rag_split import DocumentProcessor 
from vectorstore import VectorStoreManager 
from rag_chain import RAGChain 
  
class RAGSystem: 
    """Main class that orchestrates the entire RAG system.""" 
     
    def __init__(self): 
        print(" [STEP 0] Initializing RAG System Components...") 
        self.embeddings_manager = EmbeddingsManager() 
        self.s3_downloader = S3Downloader() 
        self.document_processor = DocumentProcessor() 
        self.vector_store_manager = VectorStoreManager() 
        self.rag_chain = None 
        print("✅ [STEP 0] RAG System Components Initialized.") 
     
    '''def initialize_system(self, download_new: bool = False, pdf_filename: Optional[str] = None): 
        """Initialize the complete RAG system with detailed logging.""" 
         
        print("\n" + "="*60) 
        print(" [STEP 1] STARTING RAG SYSTEM INITIALIZATION") 
        print("="*60) 
 
        # === STEP 1: Initialize Embeddings === 
        print("\n [STEP 1.1] Initializing Embeddings Model (all-MiniLM-L6-v2)...") 
        embeddings = self.embeddings_manager.initialize_embeddings() 
        print("✅ [STEP 1.1] Embeddings model loaded successfully.") 
 
        # === STEP 2: Handle PDF Download (Optional) === 
        if download_new and pdf_filename: 
            print(f"\n☁️ [STEP 1.2] DOWNLOADING '{pdf_filename}' FROM S3...") 
            try: 
                pdf_path = self.s3_downloader.download_pdf(pdf_filename) 
                print(f"✅ [STEP 1.2] Successfully downloaded: {pdf_path}") 
            except Exception as e: 
                print(f"❌ [STEP 1.2] Failed to download {pdf_filename}: {e}") 
                raise 
        else: 
            print("\n [STEP 1.2] Skipping S3 download. Using existing local PDFs in './data'...") 
 
        # === STEP 3: Check Local PDFs === 
        data_folder = "./data" 
        print(f"\n [STEP 1.3] SCANNING FOR PDF FILES IN: {os.path.abspath(data_folder)}") 
 
        pdf_files = [ 
            f for f in os.listdir(data_folder) 
            if os.path.isfile(os.path.join(data_folder, f)) and f.lower().endswith(".pdf") 
        ] 
  
        if not pdf_files: 
            print(f"❌ [STEP 1.3] NO PDF FILES FOUND in '{data_folder}'!") 
            print(f"➡️  TIP: Place at least one .pdf file in {data_folder} or use download_new=True with a valid filename.") 
            raise FileNotFoundError(f"No PDFs found in {data_folder}") 
 
        print(f"✅ [STEP 1.3] FOUND {len(pdf_files)} PDF FILE(S):") 
        for pdf in pdf_files: 
            print(f"    - {pdf}") 
 
        # === STEP 4: Load & Split All PDFs === 
        print(f"\n✂️ [STEP 1.4] LOADING AND SPLITTING PDFs INTO TEXT CHUNKS...") 
        try: 
            chunks = self.document_processor.load_and_split_all_pdfs(data_folder) 
            if not chunks: 
                raise ValueError("No text chunks generated from PDFs.") 
            print(f"✅ [STEP 1.4] SUCCESSFULLY PROCESSED {len(chunks)} TEXT CHUNKS.") 
        except Exception as e: 
            print(f"❌ [STEP 1.4] ERROR PROCESSING PDFs: {e}") 
            raise 
 
        # === STEP 5: Load or Create Vector Store === 
        print(f"\n易 [STEP 1.5] LOADING OR CREATING VECTOR STORE (ChromaDB)...") 
        try: 
            vector_store = self.vector_store_manager.load_vector_store(embeddings) 
            print("✅ [STEP 1.5] Loaded existing vector store from disk.") 
        except Exception as e: 
            print(f"⚠️ [STEP 1.5] No existing vector store found (error: {str(e)[:100]}...). Creating new one...") 
            try: 
                vector_store = self.vector_store_manager.create_vector_store(chunks, embeddings) 
                print("✅ [STEP 1.5] Created and persisted new vector store.") 
            except Exception as create_error: 
                print(f"❌ [STEP 1.5] FAILED TO CREATE VECTOR STORE: {create_error}") 
                raise 
 
        # === STEP 6: Build RAG Chain === 
        print(f"\n [STEP 1.6] BUILDING RAG CHAIN WITH LLM: qwen2.5:3b-instruct...") 
        self.rag_chain = RAGChain(vector_store, llm_model="qwen2.5:3b-instruct", context_window=4096) 
        try: 
            self.rag_chain.build_chain() 
            print("✅ [STEP 1.6] RAG Chain built successfully.") 
        except Exception as e: 
            print(f"❌ [STEP 1.6] FAILED TO BUILD RAG CHAIN: {e}") 
            raise 
 
        print("\n" + "="*60) 
        print(" [STEP 1.7] RAG SYSTEM INITIALIZATION COMPLETE!") 
        print("="*60) 
 
        return self.rag_chain 
        ''' 
    def initialize_system(self, download_new: bool = False, pdf_filename: Optional[str] = None, force_rebuild: bool = False): 
        """Initialize the complete RAG system with detailed logging.""" 
 
        print("\n" + "="*60) 
        print(" [STEP 1] STARTING RAG SYSTEM INITIALIZATION") 
        print("="*60) 
 
        # === STEP 1: Initialize Embeddings === 
        print("\n [STEP 1.1] Initializing Embeddings Model (all-MiniLM-L6-v2)...") 
        embeddings = self.embeddings_manager.initialize_embeddings() 
        print("✅ [STEP 1.1] Embeddings model loaded successfully.") 
 
        # === STEP 2: Handle PDF Download (Optional) === 
        if download_new and pdf_filename: 
            print(f"\n☁️ [STEP 1.2] DOWNLOADING '{pdf_filename}' FROM S3...") 
            try: 
                pdf_path = self.s3_downloader.download_pdf(pdf_filename) 
                print(f"✅ [STEP 1.2] Successfully downloaded: {pdf_path}") 
            except Exception as e: 
                print(f"❌ [STEP 1.2] Failed to download {pdf_filename}: {e}") 
                raise 
        else: 
            print("\n [STEP 1.2] Skipping S3 download. Using existing local PDFs in './data'...") 
 
        # === STEP 3: Check Local PDFs === 
        data_folder = "./data" 
        print(f"\n [STEP 1.3] SCANNING FOR PDF FILES IN: {os.path.abspath(data_folder)}") 
 
        pdf_files = [ 
            f for f in os.listdir(data_folder) 
            if os.path.isfile(os.path.join(data_folder, f)) and f.lower().endswith(".pdf") 
        ] 
 
        if not pdf_files: 
            print(f"❌ [STEP 1.3] NO PDF FILES FOUND in '{data_folder}'!") 
            print(f"➡️  TIP: Place at least one .pdf file in {data_folder} or use download_new=True with a valid filename.") 
            raise FileNotFoundError(f"No PDFs found in {data_folder}") 
 
        print(f"✅ [STEP 1.3] FOUND {len(pdf_files)} PDF FILE(S):") 
        for pdf in pdf_files: 
            print(f"    - {pdf}") 
 
        # === STEP 4: Load & Split All PDFs === 
        print(f"\n✂️ [STEP 1.4] LOADING AND SPLITTING PDFs INTO TEXT CHUNKS...") 
        try: 
            chunks = self.document_processor.load_and_split_all_pdfs(data_folder) 
            if not chunks: 
                raise ValueError("No text chunks generated from PDFs.") 
            print(f"✅ [STEP 1.4] SUCCESSFULLY PROCESSED {len(chunks)} TEXT CHUNKS.") 
        except Exception as e: 
            print(f"❌ [STEP 1.4] ERROR PROCESSING PDFs: {e}") 
            raise 
 
        # === STEP 5: Load or Create Vector Store === 
        print(f"\n易 [STEP 1.5] LOADING OR CREATING VECTOR STORE (ChromaDB)...") 
        vector_store = None 
 
        if not force_rebuild: 
            try: 
                vector_store = self.vector_store_manager.load_vector_store(embeddings) 
                print("✅ [STEP 1.5] Loaded existing vector store from disk.") 
            except Exception as e: 
                print(f"⚠️ [STEP 1.5] No existing vector store found (error: {str(e)[:100]}...). Creating new one...") 
 
        if vector_store is None or force_rebuild: 
            try: 
                # Delete old vector store if forcing rebuild 
                import shutil 
                if force_rebuild and os.path.exists(self.vector_store_manager.persist_directory): 
                    print("️ [STEP 1.5] Deleting old vector store for clean rebuild...") 
                    shutil.rmtree(self.vector_store_manager.persist_directory) 
                    os.makedirs(self.vector_store_manager.persist_directory, exist_ok=True) 
                vector_store = self.vector_store_manager.create_vector_store(chunks, embeddings) 
                print("✅ [STEP 1.5] Created and persisted new vector store.") 
            except Exception as create_error: 
                print(f"❌ [STEP 1.5] FAILED TO CREATE VECTOR STORE: {create_error}") 
                raise 
 
        # === STEP 6: Build RAG Chain === 
        print(f"\n [STEP 1.6] BUILDING RAG CHAIN WITH LLM: qwen2.5:3b-instruct...") 
        self.rag_chain = RAGChain(vector_store, llm_model="qwen2.5:3b-instruct", context_window=4096) 
        try: 
            self.rag_chain.build_chain() 
            print("✅ [STEP 1.6] RAG Chain built successfully.") 
        except Exception as e: 
            print(f"❌ [STEP 1.6] FAILED TO BUILD RAG CHAIN: {e}") 
            raise 
  
        print("\n" + "="*60) 
        print(" [STEP 1.7] RAG SYSTEM INITIALIZATION COMPLETE!") 
        print("="*60) 
 
        return self.rag_chain 
 
    def run_queries(self, questions: List[str]): 
        """Run a series of queries on the RAG system.""" 
        if not self.rag_chain: 
            print("❌ RAG system not initialized. Call initialize_system() first.") 
            return 
         
        print(f"\n❓ [STEP 2] RUNNING {len(questions)} QUERIES...\n") 
        for i, question in enumerate(questions, 1): 
            print(f"\n--- [QUERY {i}/{len(questions)}] ---") 
            try: 
                answer = self.rag_chain.query(question) 
                print(f" Answer: {answer}") 
            except Exception as e: 
                print(f"❌ Error on question '{question}': {e}") 
        print("\n✅ All queries completed.") 
 
 
def main(): 
    """Main function to demonstrate the RAG system.""" 
    print(" STARTING RAG SYSTEM DEMO...\n") 
 
    # Initialize the RAG system 
    rag_system = RAGSystem() 
     
    # Initialize system — set download_new=True and provide filename if needed 
    # rag_system.initialize_system(download_new=True, pdf_filename="ollamar.pdf") 
    #rag_system.initialize_system(download_new=False)  # Use local PDFs 
    rag_system.initialize_system(download_new=False, force_rebuild=True) #force rebuild using the embedding system mentioned in main 
 
    # Run some example queries 
    questions = [ 
        "Summarize the document.", 
        "What is the main idea of the PDF?", 
        "What are the key points discussed?", 
        "Explain the core concepts presented." 
    ] 
     
    rag_system.run_queries(questions) 
 
    print("\n RAG SYSTEM DEMO FINISHED.") 
 
 
if __name__ == "__main__": 
    main() 