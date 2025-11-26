import time
import logging
from typing import Dict, List
from dataclasses import dataclass, asdict
from datetime import datetime
import json

@dataclass
class PerformanceMetric:
    """Performance metric data class"""
    timestamp: str
    entity_recognition_accuracy: float
    intent_classification_accuracy: float
    response_latency_sec: float
    user_feedback_rating: float
    safety_filter_triggered: bool
    error_count: int

class PerformanceMonitor:
    """Monitor chatbot performance metrics in real-time"""
    
    def __init__(self, metrics_file: str = "./logs/metrics.jsonl"):
        """Initialize performance monitor"""
        self.metrics_file = metrics_file
        self.logger = logging.getLogger(__name__)
        self.metrics_buffer = []
        self.targets = {
            "entity_accuracy": 0.90,
            "intent_accuracy": 0.87,
            "response_latency": 2.0,
            "user_rating": 4.7
        }
    
    def record_interaction(self, 
                          entity_accuracy: float,
                          intent_accuracy: float,
                          latency: float,
                          user_feedback: float = None,
                          safety_triggered: bool = False,
                          error_occurred: bool = False):
        """Record single interaction metrics"""
        
        metric = PerformanceMetric(
            timestamp=datetime.now().isoformat(),
            entity_recognition_accuracy=entity_accuracy,
            intent_classification_accuracy=intent_accuracy,
            response_latency_sec=latency,
            user_feedback_rating=user_feedback or 0.0,
            safety_filter_triggered=safety_triggered,
            error_count=1 if error_occurred else 0
        )
        
        self.metrics_buffer.append(metric)
        
        # Log to file
        self._log_metric(metric)
        
        # Check if targets are being met
        self._check_targets(metric)
    
    def _log_metric(self, metric: PerformanceMetric):
        """Log metric to file"""
        with open(self.metrics_file, 'a') as f:
            f.write(json.dumps(asdict(metric)) + '\n')
    
    def _check_targets(self, metric: PerformanceMetric):
        """Check if performance targets are being met"""
        issues = []
        
        if metric.entity_recognition_accuracy < self.targets["entity_accuracy"]:
            issues.append(f"Entity accuracy {metric.entity_recognition_accuracy:.2%} below target {self.targets['entity_accuracy']:.2%}")
        
        if metric.intent_classification_accuracy < self.targets["intent_accuracy"]:
            issues.append(f"Intent accuracy {metric.intent_classification_accuracy:.2%} below target {self.targets['intent_accuracy']:.2%}")
        
        if metric.response_latency_sec > self.targets["response_latency"]:
            issues.append(f"Latency {metric.response_latency_sec:.2f}s exceeds target {self.targets['response_latency']:.2f}s")
        
        for issue in issues:
            self.logger.warning(f"Performance alert: {issue}")
    
    def get_summary_stats(self, window_size: int = 100) -> Dict:
        """Get summary statistics over recent interactions"""
        if not self.metrics_buffer:
            return {}
        
        recent_metrics = self.metrics_buffer[-window_size:]
        
        return {
            "avg_entity_accuracy": sum(m.entity_recognition_accuracy for m in recent_metrics) / len(recent_metrics),
            "avg_intent_accuracy": sum(m.intent_classification_accuracy for m in recent_metrics) / len(recent_metrics),
            "avg_latency": sum(m.response_latency_sec for m in recent_metrics) / len(recent_metrics),
            "avg_user_rating": sum(m.user_feedback_rating for m in recent_metrics if m.user_feedback_rating > 0) / len([m for m in recent_metrics if m.user_feedback_rating > 0]) if any(m.user_feedback_rating > 0 for m in recent_metrics) else 0,
            "safety_triggers": sum(1 for m in recent_metrics if m.safety_filter_triggered),
            "errors": sum(m.error_count for m in recent_metrics),
            "sample_size": len(recent_metrics)
        }

class EvaluationFramework:
    """Comprehensive evaluation framework"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def evaluate_entity_extraction(self, true_entities: List, predicted_entities: List) -> Dict:
        """Evaluate NER accuracy"""
        from sklearn.metrics import precision_recall_fscore_support
        
        tp = len(set(true_entities) & set(predicted_entities))
        fp = len(set(predicted_entities) - set(true_entities))
        fn = len(set(true_entities) - set(predicted_entities))
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn
        }
    
    def evaluate_intent_classification(self, true_intents: List, predicted_intents: List) -> Dict:
        """Evaluate intent classification accuracy"""
        from sklearn.metrics import accuracy_score, f1_score, classification_report
        
        accuracy = accuracy_score(true_intents, predicted_intents)
        f1 = f1_score(true_intents, predicted_intents, average='weighted')
        
        return {
            "accuracy": accuracy,
            "f1_score": f1,
            "report": classification_report(true_intents, predicted_intents)
        }
    
    def evaluate_response_latency(self, latencies: List[float]) -> Dict:
        """Evaluate response latency"""
        import numpy as np
        
        return {
            "mean_latency": np.mean(latencies),
            "median_latency": np.median(latencies),
            "p95_latency": np.percentile(latencies, 95),
            "p99_latency": np.percentile(latencies, 99),
            "max_latency": np.max(latencies)
        }
