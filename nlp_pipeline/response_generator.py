import openai
from typing import Dict, Tuple
import logging
from config import Config
from .safety_filter import SafetyFilter

class ResponseGenerator:
    """Generate medical chatbot responses using LLMs"""
    
    SYSTEM_PROMPTS = {
        "symptom_inquiry": "You are a helpful medical information assistant. Provide general information about symptoms. Always emphasize the need for professional medical consultation.",
        "disease_information": "Provide factual, evidence-based information about diseases and conditions from reliable sources like PubMed.",
        "medication_info": "Share general medication information including common uses and general side effects, but never prescribe.",
        "general_health": "Offer general health and wellness information based on established medical guidelines.",
        "resource_request": "Recommend reliable medical resources, support groups, and healthcare organizations."
    }
    
    SAFETY_DISCLAIMER = "⚠️ **Medical Disclaimer**: This information is for educational purposes only. Always consult with a qualified healthcare professional for medical advice."
    
    def __init__(self):
        """Initialize response generator"""
        openai.api_key = Config.API.OPENAI_API_KEY
        self.safety_filter = SafetyFilter()
        self.logger = logging.getLogger(__name__)
    
    def generate_response(self, user_input: str, intent: str, entities: list, context: Dict = None) -> Tuple[str, bool, float]:
        """
        Generate safe medical response
        
        Args:
            user_input: User question
            intent: Classified intent
            entities: Extracted medical entities
            context: Conversation context
            
        Returns:
            Tuple of (response_text, is_safe, confidence_score)
        """
        # Check safety before generating
        is_safe, safety_score = self.safety_filter.check_query_safety(user_input)
        
        if not is_safe:
            return self.safety_filter.get_safety_response(), False, safety_score
        
        # Build prompt with context
        system_prompt = self.SYSTEM_PROMPTS.get(intent, self.SYSTEM_PROMPTS["general_health"])
        user_prompt = self._build_prompt(user_input, entities, context)
        
        try:
            response = openai.ChatCompletion.create(
                model=Config.MODEL.GPT_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.7,
                max_tokens=500,
                top_p=0.95
            )
            
            generated_text = response.choices[0].message.content
            
            # Add safety disclaimer
            final_response = f"{generated_text}\n\n{self.SAFETY_DISCLAIMER}"
            
            return final_response, True, 0.85
            
        except Exception as e:
            self.logger.error(f"Response generation failed: {e}")
            return "I encountered an issue processing your request. Please try again.", False, 0.0
    
    def _build_prompt(self, user_input: str, entities: list, context: Dict) -> str:
        """Build enhanced prompt with entity context"""
        prompt = f"User question: {user_input}\n\n"
        
        if entities:
            prompt += "Related medical entities: "
            entity_texts = [f"{e.text} ({e.entity_type})" for e in entities]
            prompt += ", ".join(entity_texts) + "\n\n"
        
        if context and context.get("history"):
            prompt += "Conversation context (previous topics): "
            prev_intents = [h["intent"] for h in context["history"][-3:]]
            prompt += ", ".join(prev_intents) + "\n\n"
        
        return prompt

class KnowledgeBaseIntegration:
    """Integrate medical knowledge bases (PubMed, MedQuAD)"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.kb_cache = {}
    
    def retrieve_relevant_context(self, entities: list, intent: str, max_results: int = 3) -> Dict:
        """
        Retrieve relevant medical context from knowledge bases
        
        Args:
            entities: Extracted medical entities
            intent: User intent
            max_results: Maximum results to retrieve
            
        Returns:
            Dictionary with retrieved context
        """
        context = {
            "pubmed_sources": [],
            "medquad_answers": [],
            "relevant_guidelines": []
        }
        
        if not entities:
            return context
        
        # Search for entity-related information
        for entity in entities:
            if entity.entity_type in ["DISEASE", "DRUG", "PROCEDURE"]:
                # In production, integrate actual API calls to PubMed/MedQuAD
                retrieved = self._query_knowledge_base(entity.text, max_results)
                context["pubmed_sources"].extend(retrieved)
        
        return context
    
    def _query_knowledge_base(self, query: str, max_results: int) -> list:
        """Query external knowledge bases (PubMed, MedQuAD APIs)"""
        # Placeholder for actual API integration
        return [
            {
                "title": f"Information about {query}",
                "source": "PubMed/MedQuAD",
                "relevance": 0.85
            }
        ]
