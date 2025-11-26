import spacy
from typing import List, Dict, Tuple
from dataclasses import dataclass
import logging
from config import Config

@dataclass
class MedicalEntity:
    """Represents a medical entity"""
    text: str
    entity_type: str
    confidence: float
    start_char: int
    end_char: int

class EntityExtractor:
    """Extract medical entities using spaCy and BioBERT"""
    
    def __init__(self, model_name: str = None):
        """Initialize entity extractor"""
        # Use configured model by default
        requested_model = model_name or Config.MODEL.SPACY_MODEL
        self.nlp = None
        self.model_name = None
        self.fallback_used = False

        try:
            self.nlp = spacy.load(requested_model)
            self.model_name = requested_model
            logging.info(f"Loaded spaCy model: {requested_model}")
        except OSError:
            logging.warning(f"Model {requested_model} not found. Attempting fallback to 'en_core_web_sm' (reduced NER).")
            try:
                self.nlp = spacy.load("en_core_web_sm")
                self.model_name = "en_core_web_sm"
                self.fallback_used = True
                logging.info("Loaded fallback spaCy model: en_core_web_sm")
            except OSError:
                logging.warning(
                    f"No spaCy models found. Install one with:\n"
                    f"  python -m spacy download {requested_model}\n"
                    "or\n"
                    "  python -m spacy download en_core_web_sm\n"
                )
                self.nlp = None
        
        self.entity_types = {
            "DISEASE": "Disease or medical condition",
            "SYMPTOM": "Symptom or clinical sign",
            "DRUG": "Medication or pharmaceutical",
            "BODY_PART": "Anatomical structure",
            "PROCEDURE": "Medical procedure",
            "TEST": "Diagnostic test"
        }
        
        self.logger = logging.getLogger(__name__)
    
    def extract_entities(self, text: str) -> List[MedicalEntity]:
        """
        Extract medical entities from text
        
        Args:
            text: Input medical text
            
        Returns:
            List of MedicalEntity objects
        """
        if not self.nlp:
            return []
        
        doc = self.nlp(text)
        entities = []
        
        for ent in doc.ents:
            # Filter for medical entity types
            if ent.label_ in self.entity_types:
                entity = MedicalEntity(
                    text=ent.text,
                    entity_type=ent.label_,
                    confidence=ent._.scispacy_confidence if hasattr(ent._, 'scispacy_confidence') else 0.95,
                    start_char=ent.start_char,
                    end_char=ent.end_char
                )
                entities.append(entity)
        
        return entities
    
    def get_entity_relations(self, text: str) -> Dict[str, List[str]]:
        """
        Extract entity relationships (e.g., symptom -> disease)
        
        Args:
            text: Input medical text
            
        Returns:
            Dictionary of entity relationships
        """
        if not self.nlp:
            # Return empty structure when no model is loaded
            return {entity_type: [] for entity_type in self.entity_types}
        
        doc = self.nlp(text)
        relations = {entity_type: [] for entity_type in self.entity_types}
        
        for ent in doc.ents:
            if ent.label_ in relations:
                relations[ent.label_].append(ent.text)
        
        return relations
    
    def filter_entities_by_confidence(self, entities: List[MedicalEntity], threshold: float = 0.75) -> List[MedicalEntity]:
        """Filter entities by confidence score"""
        return [e for e in entities if e.confidence >= threshold]

class MedicalNERPipeline:
    """Complete Named Entity Recognition pipeline for medical texts"""
    
    def __init__(self):
        self.extractor = EntityExtractor()
        self.logger = logging.getLogger(__name__)
    
    def process(self, text: str, confidence_threshold: float = 0.75) -> Dict:
        """
        Process text through NER pipeline
        
        Args:
            text: Input text
            confidence_threshold: Minimum confidence for entities
            
        Returns:
            Dictionary with extracted entities and relationships
        """
        entities = self.extractor.extract_entities(text)
        filtered_entities = self.extractor.filter_entities_by_confidence(entities, confidence_threshold)
        relations = self.extractor.get_entity_relations(text)
        
        return {
            "entities": filtered_entities,
            "relations": relations,
            "entity_count": len(filtered_entities),
            "confidence_avg": sum(e.confidence for e in filtered_entities) / len(filtered_entities) if filtered_entities else 0
        }
