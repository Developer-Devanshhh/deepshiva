import os
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_community.tools.tavily_search import TavilySearchResults
from src.retrieval.retriever import Retriever
from src.vector_store.chroma_manager import ChromaDBManager

load_dotenv()

class AppServices:
    """Singleton class to hold all initialized services for the application."""
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(AppServices, cls).__new__(cls)
            
            # --- 1. Load Keys and Settings ---
            openai_api_key = os.getenv("OPENAI_API_KEY")
            tavily_api_key = os.getenv("TAVILY_API_KEY")
            
            if not openai_api_key: raise ValueError("OPENAI_API_KEY not found in .env file.")
            if not tavily_api_key: raise ValueError("TAVILY_API_KEY not found in .env file.")
            
            model_name = "gpt-4o-mini"
            temperature = 0.7
            
            # --- 2. Initialize LLM and Web Search Tool ---
            print("   -> Initializing LLM and Web Search...")
            cls._instance.llm = ChatOpenAI(model=model_name, temperature=temperature, api_key=openai_api_key)
            cls._instance.search_tool = TavilySearchResults(api_key=tavily_api_key, max_results=5)
            print("   ✓ LLM and Web Search ready.")

            # --- 3. Initialize RAG System ---
            print("   -> Initializing RAG System...")
            try:
                chroma_manager = ChromaDBManager()
                cls._instance.rag_retriever = Retriever(chroma_manager, use_reranking=True)
                print("   ✓ RAG System ready.")
            except Exception as e:
                print(f"   ⚠️  Could not initialize RAG system: {e}. AYUSH agent will be disabled.")
                cls._instance.rag_retriever = None

        return cls._instance

def get_services():
    return AppServices()


class HealthcareConfig:
    """Configuration for the healthcare workflow"""
    
    def __init__(
        self,
        openai_api_key: Optional[str] = None,
        tavily_api_key: Optional[str] = None,
        model: str = "gpt-4o-mini",
        temperature: float = 0.7,
    ):
        # Use provided keys or load from environment
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        self.tavily_api_key = tavily_api_key or os.getenv("TAVILY_API_KEY")
        self.model = model
        self.temperature = temperature
        
        # Validate keys
        if not self.openai_api_key:
            raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY in .env file.")
        if not self.tavily_api_key:
            raise ValueError("Tavily API key not found. Set TAVILY_API_KEY in .env file.")
        
        # Initialize LLM
        self.llm = ChatOpenAI(
            model=model,
            temperature=temperature,
            api_key=self.openai_api_key
        )
        
        # Initialize search tool
        self.search_tool = TavilySearchResults(
            api_key=self.tavily_api_key,
            max_results=5
        )
        
        # --- NEW: Initialize RAG System ---
        print("   -> Initializing RAG System...")
        
        # Define paths for RAG data
        self.BASE_DIR = Path(__file__).parent.parent
        self.CHROMA_DB_DIR = self.BASE_DIR / "data" / "chroma_db"
        self.CHROMA_DB_DIR.mkdir(parents=True, exist_ok=True)
        
        # Get RAG settings from environment or use defaults
        self.collection_name = os.getenv("CHROMA_COLLECTION_NAME", "ayurveda_docs")

        # Instantiate ChromaDBManager and Retriever
        try:
            self.chroma_manager = ChromaDBManager(collection_name=self.collection_name)
            self.rag_retriever = Retriever(self.chroma_manager, use_reranking=True)
            print("   ✓ RAG System ready.")
        except Exception as e:
            print(f"   ⚠️  Could not initialize RAG system: {e}")
            print("      AYUSH agent will have limited capabilities.")
            self.rag_retriever = None
        # ------------------------------------