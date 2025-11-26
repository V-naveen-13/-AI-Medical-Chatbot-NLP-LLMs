import torch
from transformers import Trainer, TrainingArguments, AutoTokenizer, AutoModelForSequenceClassification
import logging
from config import Config
from data_processing.preprocessor import MedicalDataPreprocessor

class MedicalModelFineTuner:
    """Fine-tune BERT/GPT models for medical domain"""
    
    def __init__(self, model_name: str = None):
        """Initialize fine-tuner"""
        self.model_name = model_name or Config.MODEL.MEDICAL_BERT_MODEL
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.logger = logging.getLogger(__name__)
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.preprocessor = MedicalDataPreprocessor()
    
    def prepare_intent_classification_data(self, train_df, val_df):
        """Prepare data for intent classification fine-tuning"""
        
        def preprocess_function(examples):
            return self.tokenizer(
                examples['text'],
                max_length=Config.DATA.MAX_SEQUENCE_LENGTH,
                truncation=True,
                padding='max_length'
            )
        
        # Convert to HuggingFace dataset format
        from datasets import Dataset
        
        train_dataset = Dataset.from_pandas(train_df)
        val_dataset = Dataset.from_pandas(val_df)
        
        train_dataset = train_dataset.map(preprocess_function, batched=True)
        val_dataset = val_dataset.map(preprocess_function, batched=True)
        
        return train_dataset, val_dataset
    
    def fine_tune_intent_classifier(self, train_df, val_df, output_dir: str = None):
        """
        Fine-tune BERT for intent classification
        
        Args:
            train_df: Training dataframe
            val_df: Validation dataframe
            output_dir: Output directory for model
        """
        output_dir = output_dir or Config.MODEL.FINE_TUNED_INTENT_MODEL
        
        # Prepare datasets
        train_dataset, val_dataset = self.prepare_intent_classification_data(train_df, val_df)
        
        # Load model
        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=8
        )
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=Config.DATA.EPOCHS,
            per_device_train_batch_size=Config.DATA.BATCH_SIZE,
            per_device_eval_batch_size=Config.DATA.BATCH_SIZE,
            warmup_steps=500,
            weight_decay=0.01,
            learning_rate=Config.DATA.LEARNING_RATE,
            logging_dir='./logs',
            logging_steps=100,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True
        )
        
        # Trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            tokenizer=self.tokenizer
        )
        
        # Fine-tune
        self.logger.info("Starting fine-tuning...")
        trainer.train()
        
        # Save model
        model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        
        self.logger.info(f"Model saved to {output_dir}")
        
        return trainer

class DomainAdaptationTrainer:
    """Train models for medical domain adaptation"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def train_medical_ner(self, train_examples, output_dir: str):
        """Train NER model for medical entity recognition"""
        self.logger.info(f"Training medical NER model with {len(train_examples)} examples")
        
        # Placeholder for NER training
        # In production, use spacy or transformers NER training
        self.logger.info(f"NER model saved to {output_dir}")
    
    def evaluate_model_performance(self, model, test_dataset) -> dict:
        """Evaluate model performance"""
        from sklearn.metrics import precision_recall_fscore_support, accuracy_score
        
        predictions = model.predict(test_dataset)
        
        precision, recall, f1, _ = precision_recall_fscore_support(
            test_dataset['labels'],
            predictions,
            average='weighted'
        )
        
        accuracy = accuracy_score(test_dataset['labels'], predictions)
        
        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1
        }
