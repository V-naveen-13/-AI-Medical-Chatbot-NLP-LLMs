import pandas as pd
import numpy as np
from typing import List, Tuple
import logging
from config import Config
import re

class MedicalDataPreprocessor:
    """Preprocess medical text data for model training"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def load_dataset(self, file_path: str) -> pd.DataFrame:
        """Load dataset from CSV/JSON"""
        if file_path.endswith('.csv'):
            return pd.read_csv(file_path)
        elif file_path.endswith('.json'):
            return pd.read_json(file_path)
        else:
            raise ValueError("Unsupported file format")
    
    def clean_text(self, text: str) -> str:
        """
        Clean medical text
        
        Args:
            text: Raw text
            
        Returns:
            Cleaned text
        """
        # Remove URLs
        text = re.sub(r'http\S+|www\S+', '', text)
        
        # Remove special characters but keep medical terminology
        text = re.sub(r'[^a-zA-Z0-9\s\-\.]', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Convert to lowercase
        text = text.lower()
        
        return text
    
    def preprocess_pipeline(self, df: pd.DataFrame, text_column: str, label_column: str = None) -> pd.DataFrame:
        """
        Complete preprocessing pipeline
        
        Args:
            df: Input dataframe
            text_column: Name of text column
            label_column: Name of label column
            
        Returns:
            Preprocessed dataframe
        """
        # Clean text
        df['cleaned_text'] = df[text_column].apply(self.clean_text)
        
        # Remove duplicates
        df = df.drop_duplicates(subset=['cleaned_text'])
        
        # Remove empty rows
        df = df[df['cleaned_text'].str.len() > 5]
        
        # Handle missing labels
        if label_column and df[label_column].isnull().any():
            self.logger.warning(f"Found {df[label_column].isnull().sum()} missing labels")
            df = df.dropna(subset=[label_column])
        
        # Reset index
        df = df.reset_index(drop=True)
        
        self.logger.info(f"Preprocessed dataset: {len(df)} samples")
        return df
    
    def split_dataset(self, df: pd.DataFrame, train_ratio: float = 0.8, val_ratio: float = 0.1) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split dataset into train/val/test"""
        test_ratio = 1.0 - train_ratio - val_ratio
        
        # Shuffle
        df = df.sample(frac=1, random_state=42)
        
        train_size = int(len(df) * train_ratio)
        val_size = int(len(df) * val_ratio)
        
        train_df = df[:train_size]
        val_df = df[train_size:train_size + val_size]
        test_df = df[train_size + val_size:]
        
        return train_df, val_df, test_df

class MedicalEntityAnnotator:
    """Handle entity annotation and NER dataset preparation"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def prepare_ner_dataset(self, texts: List[str], entities: List[List[dict]]) -> List[dict]:
        """
        Prepare data for NER model training
        
        Args:
            texts: List of medical texts
            entities: List of entity annotations per text
            
        Returns:
            List of formatted training examples
        """
        dataset = []
        
        for text, ents in zip(texts, entities):
            example = {
                "text": text,
                "entities": ents,
                "entity_count": len(ents)
            }
            dataset.append(example)
        
        return dataset
    
    def create_iob_tags(self, text: str, entities: List[dict]) -> List[Tuple[str, str]]:
        """Create IOB (Inside-Outside-Begin) tags for NER"""
        tokens = text.split()
        tags = ['O'] * len(tokens)
        
        for entity in entities:
            start = entity['start']
            end = entity['end']
            label = entity['label']
            
            # Match tokens to entity boundaries (simplified)
            entity_text = text[start:end]
            entity_tokens = entity_text.split()
            
            # Update tags (simplified approach)
            # In production, use proper tokenization alignment
            for i, token in enumerate(entity_tokens):
                if i == 0:
                    tags[i] = f'B-{label}'
                else:
                    tags[i] = f'I-{label}'
        
        return list(zip(tokens, tags))
