import os
from dataclasses import dataclass
from typing import Dict, List

@dataclass
class ModelConfig:
    """Configuration for NLP models"""
    BERT_MODEL: str = "bert-base-uncased"
    MEDICAL_BERT_MODEL: str = "dmis-lab/biobert-v1.1"
    GPT_MODEL: str = "gpt-3.5-turbo"
    LLAMA_MODEL: str = "meta-llama/Llama-2-7b-hf"
    SPACY_MODEL: str = "en_core_sci_md"
    
    # Model paths
    FINE_TUNED_INTENT_MODEL: str = "./models/intent_classifier"
    FINE_TUNED_NER_MODEL: str = "./models/ner_model"
    
    # Performance targets
    TARGET_ENTITY_ACCURACY: float = 0.90
    TARGET_INTENT_ACCURACY: float = 0.87
    TARGET_LATENCY_SEC: float = 2.0
    TARGET_USER_RATING: float = 4.7

@dataclass
class APIConfig:
    """API configurations"""
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    HUGGINGFACE_API_KEY: str = os.getenv("HUGGINGFACE_API_KEY", "")
    
@dataclass
class DataConfig:
    """Data paths and preprocessing settings"""
    PUBMED_DATA_PATH: str = "./data/pubmed_data"
    MEDQUAD_DATA_PATH: str = "./data/medquad_data"
    TRAINING_DATA_PATH: str = "./data/training_data"
    PROCESSED_DATA_PATH: str = "./data/processed"
    
    # Preprocessing parameters
    MAX_SEQUENCE_LENGTH: int = 512
    BATCH_SIZE: int = 16
    LEARNING_RATE: float = 2e-5
    EPOCHS: int = 3
    VALIDATION_SPLIT: float = 0.1

@dataclass
class SafetyConfig:
    """Safety and ethical constraints"""
    DIAGNOSTIC_KEYWORDS: List[str] = None
    ALLOWED_INTENT_CATEGORIES: List[str] = None
    RESPONSE_CONFIDENCE_THRESHOLD: float = 0.75
    ENABLE_DIAGNOSTIC_BLOCK: bool = True
    
    def __post_init__(self):
        if self.DIAGNOSTIC_KEYWORDS is None:
            self.DIAGNOSTIC_KEYWORDS = [
                "diagnose", "diagnosis", "disease", "condition", "treatment plan",
                "prescription", "medication dosage", "surgery recommendation"
            ]
        
        if self.ALLOWED_INTENT_CATEGORIES is None:
            self.ALLOWED_INTENT_CATEGORIES = [
                "symptom_inquiry", "information_request", "general_health",
                "disease_information", "medication_info", "resource_request"
            ]

@dataclass
class StreamlitConfig:
    """Streamlit UI configurations"""
    PAGE_TITLE: str = "AI Medical Chatbot"
    PAGE_ICON: str = "🏥"
    LAYOUT: str = "wide"
    MAX_CHAT_HISTORY: int = 20
    RESPONSE_ANIMATION_SPEED: float = 0.02

class Config:
    """Master configuration class"""
    MODEL = ModelConfig()
    API = APIConfig()
    DATA = DataConfig()
    SAFETY = SafetyConfig()
    STREAMLIT = StreamlitConfig()
    
    # Logging
    LOG_LEVEL: str = "INFO"
    LOG_FILE: str = "./logs/chatbot.log"

# Ensure directories exist
os.makedirs(Config.DATA.PROCESSED_DATA_PATH, exist_ok=True)
os.makedirs(os.path.dirname(Config.LOG_FILE), exist_ok=True)
os.makedirs("./models", exist_ok=True)
