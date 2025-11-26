import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import Dict, Tuple
import logging
from config import Config

class IntentClassifier:
    """Classify user intents using fine-tuned BERT"""
    
    INTENT_LABELS = {
        0: "symptom_inquiry",
        1: "information_request",
        2: "general_health",
        3: "disease_information",
        4: "medication_info",
        5: "resource_request",
        6: "appointment_scheduling",
        7: "emergency_alert"
    }
    
    def __init__(self, model_path: str = None, use_gpu: bool = True):
        """Initialize intent classifier"""
        self.device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")
        self.model_path = model_path or Config.MODEL.FINE_TUNED_INTENT_MODEL
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(Config.MODEL.MEDICAL_BERT_MODEL)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_path if model_path else Config.MODEL.MEDICAL_BERT_MODEL,
                num_labels=len(self.INTENT_LABELS)
            )
            self.model.to(self.device)
            self.model.eval()
        except Exception as e:
            logging.error(f"Failed to load model: {e}")
            raise
        
        self.logger = logging.getLogger(__name__)
    
    def classify(self, text: str) -> Tuple[str, float]:
        """
        Classify user intent from text
        
        Args:
            text: User input text
            
        Returns:
            Tuple of (intent_label, confidence_score)
        """
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=Config.DATA.MAX_SEQUENCE_LENGTH
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=1)
            
            confidence, predicted_class = torch.max(probabilities, dim=1)
            
            intent = self.INTENT_LABELS[predicted_class.item()]
            confidence_score = confidence.item()
        
        return intent, confidence_score
    
    def classify_batch(self, texts: list) -> list:
        """Classify multiple texts in batch"""
        results = []
        for text in texts:
            intent, confidence = self.classify(text)
            results.append({
                "text": text,
                "intent": intent,
                "confidence": confidence
            })
        return results
    
    def is_valid_intent(self, intent: str) -> bool:
        """Check if intent is valid and safe"""
        allowed_intents = Config.SAFETY.ALLOWED_INTENT_CATEGORIES
        return intent in allowed_intents

class IntentContext:
    """Manage conversation context and intent flow"""
    
    def __init__(self, max_history: int = 10):
        self.history = []
        self.max_history = max_history
        self.current_intent = None
        self.logger = logging.getLogger(__name__)
    
    def add_to_history(self, user_input: str, intent: str, confidence: float):
        """Add interaction to history"""
        self.history.append({
            "user_input": user_input,
            "intent": intent,
            "confidence": confidence
        })
        
        if len(self.history) > self.max_history:
            self.history.pop(0)
        
        self.current_intent = intent
    
    def get_context_summary(self) -> Dict:
        """Get summary of conversation context"""
        if not self.history:
            return {"context": "no_context", "dominant_intent": None}
        
        intent_counts = {}
        for item in self.history:
            intent = item["intent"]
            intent_counts[intent] = intent_counts.get(intent, 0) + 1
        
        dominant_intent = max(intent_counts, key=intent_counts.get)
        
        return {
            "context": "conversation_active",
            "dominant_intent": dominant_intent,
            "history_length": len(self.history),
            "intent_distribution": intent_counts
        }
