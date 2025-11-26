# 🚀 AI Medical Chatbot - Setup & Execution Guide

## Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- OpenAI API key
- HuggingFace API key (optional)

## Step 1: Clone/Prepare Project

```bash
# Navigate to project directory
cd "c:\Users\navee\Documents\APPLY 01\MSC DS\Github\AI Medical Chatbot — NLPLLMs\AI-Medical-Chatbot"
```

## Step 2: Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate

# On macOS/Linux:
source venv/bin/activate
```

## Step 3: Install Dependencies

```bash
# Upgrade pip
python -m pip install --upgrade pip

# Install all required packages
pip install -r requirements.txt

# Download spaCy medical models (required for entity extraction)
python -m spacy download en_core_sci_md

# Verify installations
pip list
```

## Step 4: Configure Environment Variables

Create a `.env` file in the project root:

```bash
# Windows
echo OPENAI_API_KEY=your_openai_api_key_here > .env
echo HUGGINGFACE_API_KEY=your_huggingface_key_here >> .env

# macOS/Linux
cat > .env << EOF
OPENAI_API_KEY=your_openai_api_key_here
HUGGINGFACE_API_KEY=your_huggingface_key_here
EOF
```

**Get API Keys:**
- OpenAI: https://platform.openai.com/api-keys
- HuggingFace: https://huggingface.co/settings/tokens

## Step 5: Create Directory Structure

```bash
# Ensure all required directories exist
mkdir -p data\processed
mkdir -p models
mkdir -p logs

# Create __init__.py files in packages
touch nlp_pipeline\__init__.py
touch data_processing\__init__.py
touch training\__init__.py
touch monitoring\__init__.py
touch ui\__init__.py
```

## Step 6: Run the Streamlit App

```bash
# From project root directory
streamlit run ui/streamlit_app.py

# Or with custom host/port
streamlit run ui/streamlit_app.py --server.port 8501 --server.address localhost
```

**Expected Output:**
```
You can now view your Streamlit app in your browser.

  URL: http://localhost:8501
```

## Step 7: Access the Chatbot

1. Open your web browser
2. Go to: `http://localhost:8501`
3. Start chatting with the medical assistant

## Troubleshooting

### Issue: Module not found error

```bash
# Solution: Verify requirements are installed
pip install -r requirements.txt

# Check specific packages
pip show streamlit transformers torch spacy
```

### Issue: spaCy model not found

```bash
# Solution: Download the model
python -m spacy download en_core_sci_md

# Alternative: Install directly
pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.8.0/en_core_sci_md-0.8.0/en_core_sci_md-0.8.0-py3-none-any.whl
```

### Issue: OpenAI API key not working

```bash
# Verify .env file exists and has correct key
cat .env

# Or set environment variable directly
# Windows PowerShell:
$env:OPENAI_API_KEY = "your_key_here"

# Windows CMD:
set OPENAI_API_KEY=your_key_here

# macOS/Linux:
export OPENAI_API_KEY="your_key_here"
```

### Issue: Port 8501 already in use

```bash
# Use different port
streamlit run ui/streamlit_app.py --server.port 8502
```

### Issue: Out of memory / GPU issues

```bash
# Use CPU only
# Edit streamlit_app.py or set environment variable:
CUDA_VISIBLE_DEVICES=-1 streamlit run ui/streamlit_app.py
```

## Running Tests & Evaluation

```bash
# Evaluate model performance
python monitoring/performance_monitor.py --evaluate

# Process and preprocess data
python data_processing/preprocessor.py --input data/raw --output data/processed

# Fine-tune models
python training/fine_tuner.py --task intent_classification
```

## Project Structure

```
AI-Medical-Chatbot/
├── config.py                          # Configuration settings
├── requirements.txt                   # Python dependencies
├── .env                              # Environment variables (create manually)
│
├── nlp_pipeline/
│   ├── __init__.py
│   ├── entity_extractor.py           # NER pipeline
│   ├── intent_classifier.py          # Intent classification
│   ├── response_generator.py         # Response generation
│   └── safety_filter.py              # Safety guardrails
│
├── data_processing/
│   ├── __init__.py
│   └── preprocessor.py               # Data preprocessing
│
├── training/
│   ├── __init__.py
│   └── fine_tuner.py                 # Model fine-tuning
│
├── monitoring/
│   ├── __init__.py
│   └── performance_monitor.py        # Performance tracking
│
├── ui/
│   ├── __init__.py
│   └── streamlit_app.py              # Main web interface
│
├── data/                             # Data directory
│   ├── raw/                          # Raw datasets
│   ├── processed/                    # Processed data
│   ├── pubmed_data/                  # PubMed documents
│   └── medquad_data/                 # MedQuAD Q&A pairs
│
├── models/                           # Trained models
│   ├── intent_classifier/
│   └── ner_model/
│
└── logs/                             # Log files
    └── metrics.jsonl                 # Performance metrics
```

## Typical Workflow

### First Time Setup
```bash
1. Create venv: python -m venv venv
2. Activate: venv\Scripts\activate
3. Install: pip install -r requirements.txt
4. Download models: python -m spacy download en_core_sci_md
5. Create .env: Configure API keys
6. Run app: streamlit run ui/streamlit_app.py
```

### Daily Usage
```bash
1. Activate venv: venv\Scripts\activate
2. Run app: streamlit run ui/streamlit_app.py
3. Access: http://localhost:8501
4. Interact with chatbot
5. Deactivate: deactivate
```

## Performance Targets

| Metric | Target | How to Monitor |
|--------|--------|----------------|
| Entity Recognition | 90%+ | Checkbox → Show Performance Stats |
| Intent Classification | 87% | Checkbox → Show Performance Stats |
| Response Latency | <2s | Metadata → Processing Latency |
| User Satisfaction | 4.7/5 | In-app feedback collection |

## Next Steps

1. ✅ Run the app with test queries
2. ✅ Check "Show Performance Stats" in sidebar
3. ✅ Review entity extraction in "Show Details" expander
4. ✅ Monitor response quality
5. ✅ Fine-tune models with your data (optional)

## Support & Documentation

- Streamlit Docs: https://docs.streamlit.io
- Transformers: https://huggingface.co/docs/transformers
- spaCy: https://spacy.io
- OpenAI API: https://platform.openai.com/docs
