import re
from typing import Tuple
import logging
from config import Config

class SafetyFilter:
    """Enforce safety constraints and ethical boundaries"""
    
    EMERGENCY_KEYWORDS = [
        "emergency", "critical", "severe", "life-threatening",
        "chest pain", "unable to breathe", "unconscious", "overdose"
    ]
    
    DIAGNOSTIC_PATTERNS = [
        r"do i have",
        r"am i suffering from",
        r"diagnosis",
        r"what disease",
        r"is it cancer",
        r"do i have.*disease"
    ]
    
    PRESCRIPTION_PATTERNS = [
        r"prescribe.*medication",
        r"recommend.*dosage",
        r"what medication should i take",
        r"give me.*medicine"
    ]
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.violation_count = 0
        self.max_violations_allowed = 5
    
    def check_query_safety(self, user_input: str) -> Tuple[bool, float]:
        """
        Check if user query is safe and compliant
        
        Args:
            user_input: User input text
            
        Returns:
            Tuple of (is_safe, confidence_score)
        """
        input_lower = user_input.lower()
        
        # Check for emergency keywords
        if self._contains_emergency_keywords(input_lower):
            self.logger.warning(f"Emergency keywords detected: {user_input}")
            return True, 0.95  # Allow but flag as emergency
        
        # Check for diagnostic requests (violation)
        if self._contains_diagnostic_request(input_lower):
            self.logger.warning(f"Diagnostic request blocked: {user_input}")
            self.violation_count += 1
            return False, 0.2
        
        # Check for prescription requests (violation)
        if self._contains_prescription_request(input_lower):
            self.logger.warning(f"Prescription request blocked: {user_input}")
            self.violation_count += 1
            return False, 0.15
        
        # Check for concerning patterns
        if self._contains_harmful_intent(input_lower):
            self.logger.warning(f"Harmful intent detected: {user_input}")
            return False, 0.1
        
        return True, 0.9
    
    def _contains_emergency_keywords(self, text: str) -> bool:
        """Detect emergency situations"""
        return any(keyword in text for keyword in self.EMERGENCY_KEYWORDS)
    
    def _contains_diagnostic_request(self, text: str) -> bool:
        """Detect diagnostic requests (not allowed)"""
        if not Config.SAFETY.ENABLE_DIAGNOSTIC_BLOCK:
            return False
        
        return any(re.search(pattern, text) for pattern in self.DIAGNOSTIC_PATTERNS)
    
    def _contains_prescription_request(self, text: str) -> bool:
        """Detect prescription requests (not allowed)"""
        return any(re.search(pattern, text) for pattern in self.PRESCRIPTION_PATTERNS)
    
    def _contains_harmful_intent(self, text: str) -> bool:
        """Detect potentially harmful queries"""
        harmful_patterns = [r"self-harm", r"suicide", r"poison", r"overdose"]
        return any(re.search(pattern, text) for pattern in harmful_patterns)
    
    def get_safety_response(self) -> str:
        """Get appropriate safety-related response"""
        return (
            "I appreciate your question, but I'm unable to provide that type of assistance. "
            "I can offer general medical information, but I cannot:\n\n"
            "❌ Diagnose diseases or conditions\n"
            "❌ Prescribe medications or dosages\n"
            "❌ Provide specific medical advice\n\n"
            "For these concerns, please consult with a qualified healthcare professional. "
            "If you're experiencing an emergency, please call emergency services (911 in US)."
        )
    
    def check_violation_limits(self) -> bool:
        """Check if violation limits exceeded"""
        if self.violation_count >= self.max_violations_allowed:
            self.logger.error("Maximum safety violations exceeded. Session terminated.")
            return False
        return True
    
    def add_ethical_constraints(self, response: str) -> str:
        """Add ethical disclaimers to responses"""
        constraints = (
            "\n\n**Important**: This is general information only and should not replace "
            "professional medical advice. Always consult a healthcare provider."
        )
        return response + constraints
