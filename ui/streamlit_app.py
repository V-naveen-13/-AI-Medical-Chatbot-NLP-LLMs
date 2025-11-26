import streamlit as st
import time
import logging
import sys
import os
import subprocess
import shutil  # <-- existing import
from datetime import datetime
from typing import Dict, Optional
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Check for required packages
def check_and_install_dependencies():
    """Check for missing packages with retry logic"""
    required_packages = {
        'torch': 'torch',
        'transformers': 'transformers',
        'sklearn': 'scikit-learn',
        'pandas': 'pandas',
        'numpy': 'numpy',
        'openai': 'openai'
    }
    
    optional_packages = {
        'spacy': 'spacy'
    }
    
    missing_packages = []
    missing_optional = []
    
    for import_name, pip_name in required_packages.items():
        try:
            __import__(import_name)
        except ImportError:
            missing_packages.append((import_name, pip_name))
    
    for import_name, pip_name in optional_packages.items():
        try:
            __import__(import_name)
        except ImportError:
            missing_optional.append((import_name, pip_name))
    
    if missing_packages:
        st.error("❌ Missing Required Dependencies Detected")
        st.markdown("""
        ### Install Missing Packages
        
        Run the following command in your terminal:
        
        **Windows:**
        ```bash
        python install_dependencies.py
        ```
        
        **Or manually:**
        ```bash
        pip install torch transformers scikit-learn pandas numpy openai
        ```
        
        Then restart the app:
        ```bash
        streamlit run ui/streamlit_app.py
        ```
        """)
        st.stop()
    
    if missing_optional:
        st.warning("⚠️ Optional spacy package not found. Installing...")
        for import_name, pip_name in missing_optional:
            install_spacy_with_retry(pip_name)

def conda_is_available() -> bool:
    """Return True if 'conda' is on PATH."""
    return shutil.which("conda") is not None

def locate_conda_common_paths() -> Optional[str]:
    """Search common installation locations for conda executable and return its full path if found."""
    # Common Windows and *nix locations for Anaconda / Miniconda
    candidates = []
    home = Path.home()
    candidates += [
        home / "Anaconda3" / "Scripts" / "conda.exe",
        home / "Miniconda3" / "Scripts" / "conda.exe",
        Path("C:/ProgramData/Anaconda3/Scripts/conda.exe"),
        Path("C:/ProgramData/Miniconda3/Scripts/conda.exe"),
        home / "anaconda3" / "bin" / "conda",
        home / "miniconda3" / "bin" / "conda",
        Path("/opt/anaconda3/bin/conda"),
        Path("/opt/miniconda3/bin/conda"),
    ]
    for p in candidates:
        try:
            if p.exists():
                return str(p)
        except Exception:
            continue
    return None

def install_spacy_with_retry(package_name: str, max_retries: int = 3):
    """Install spacy with retry logic and clearer fallback guidance when 'conda' is not present.

    On Windows, avoid attempting a from-source pip build if Visual C++ Build Tools are missing;
    instead, provide explicit instructions to the user.
    """
    # Quick check for Windows + likely missing Visual C++ toolchain:
    is_windows = os.name == "nt"
    # If on Windows and conda is not available, warn and present clear manual steps instead of repeated builds
    if is_windows and not conda_is_available():
        st.warning(
            "⚠️ Installing spaCy from pip on Windows often requires Microsoft Visual C++ Build Tools.\n\n"
            "Recommended options:\n\n"
            "1) Use conda (preferred):\n"
            "   - Install Miniconda/Anaconda and run:\n"
            "     conda create -n myenv python=3.10\n"
            "     conda activate myenv\n"
            "     conda install -c conda-forge spacy\n"
            "     python -m spacy download en_core_web_sm\n\n"
            "2) OR install Microsoft C++ Build Tools and retry pip install:\n"
            "   - Install: https://visualstudio.microsoft.com/visual-cpp-build-tools/\n"
            "   - Then run in terminal:\n"
            "     python -m pip install --upgrade pip setuptools wheel\n"
            "     python -m pip install spacy\n"
            "     python -m spacy download en_core_web_sm\n\n"
            "The app will continue to run with reduced NER capabilities until spaCy and its model are installed."
        )
        return False

    # Otherwise, attempt pip install with retries (existing logic)
    for attempt in range(max_retries):
        try:
            logger.info(f"Installing {package_name} (Attempt {attempt + 1}/{max_retries})...")
            subprocess.check_call([
                sys.executable, "-m", "pip", "install",
                "--no-cache-dir", package_name
            ])
            logger.info(f"✅ {package_name} installed successfully")
            return True
        except subprocess.CalledProcessError as e:
            logger.warning(f"⚠️ Installation attempt {attempt + 1} failed: {e}")
            if attempt == max_retries - 1:
                conda_on_path = conda_is_available()
                conda_loc = locate_conda_common_paths()
                if conda_on_path:
                    extra = (
                        "You have conda on PATH. Try:\n\n"
                        "1. conda create -n myenv python=3.10\n"
                        "2. conda activate myenv\n"
                        "3. conda install -c conda-forge spacy\n"
                        "4. python -m spacy download en_core_web_sm\n"
                    )
                elif conda_loc:
                    extra = (
                        "A conda executable was found on your system at:\n\n"
                        f"    {conda_loc}\n\n"
                        "You can either add its parent folder to your PATH or run it directly (see README).\n"
                    )
                else:
                    extra = (
                        "Either install Microsoft C++ Build Tools (Windows) or use conda as shown above.\n"
                        "Visual C++ tools: https://visualstudio.microsoft.com/visual-cpp-build-tools/\n"
                    )
                st.warning(f"""
                ⚠️ Could not install {package_name} after {max_retries} attempts.

                Quick fixes:
                1. Upgrade packaging tools: `python -m pip install --upgrade pip setuptools wheel`
                2. Try manual pip install: `python -m pip install spacy`
                3. Download model: `python -m spacy download en_core_web_sm`

                {extra}
                The chatbot will work with reduced NER capabilities until spaCy and its model are installed.
                """)
                return False
            time.sleep(2)
    return False

# Check dependencies first
check_and_install_dependencies()

try:
    from config import Config
    from nlp_pipeline.entity_extractor import MedicalNERPipeline
    from nlp_pipeline.intent_classifier import IntentClassifier, IntentContext
    from nlp_pipeline.response_generator import ResponseGenerator, KnowledgeBaseIntegration
    from nlp_pipeline.safety_filter import SafetyFilter
    from monitoring.performance_monitor import PerformanceMonitor
except ImportError as e:
    st.error(f"❌ Import Error: {str(e)}\n\nPlease ensure all modules are correctly installed and the project structure is intact.")
    logger.error(f"Import failed: {e}")
    st.stop()

# Page configuration
try:
    st.set_page_config(
        page_title=Config.STREAMLIT.PAGE_TITLE,
        page_icon=Config.STREAMLIT.PAGE_ICON,
        layout=Config.STREAMLIT.LAYOUT
    )
except Exception as e:
    logger.error(f"Page config error: {e}")

# Initialize components
@st.cache_resource
def load_components() -> Dict:
    """Load NLP components (cached)"""
    try:
        components = {
            "ner_pipeline": MedicalNERPipeline(),
            "intent_classifier": IntentClassifier(),
            "response_generator": ResponseGenerator(),
            "safety_filter": SafetyFilter(),
            "kb_integration": KnowledgeBaseIntegration(),
            "performance_monitor": PerformanceMonitor()
        }
        logger.info("✅ All components loaded successfully")
        return components
    except Exception as e:
        logger.error(f"Component loading error: {e}")
        st.error(f"❌ Failed to load NLP components: {str(e)}")
        st.stop()

# Streamlit UI
st.title(f"{Config.STREAMLIT.PAGE_ICON} {Config.STREAMLIT.PAGE_TITLE}")

st.markdown("""
    ### Welcome to Your Medical Information Assistant
    
    This chatbot provides **general medical information only** and cannot:
    - ❌ Diagnose diseases or conditions
    - ❌ Prescribe medications
    - ❌ Replace professional medical advice
    
    **For emergencies, call 911 immediately.**
""")

# Load components
components = load_components()

# Initialize session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
    st.session_state.intent_context = IntentContext()
    st.session_state.conversation_start = datetime.now()

# Sidebar - Information
with st.sidebar:
    st.header("ℹ️ Information")
    st.markdown("""
    **How to use:**
    1. Ask general medical questions
    2. Ask about symptoms, diseases, or medications
    3. Request reliable health resources
    
    **Limitations:**
    - This is an AI assistant, not a doctor
    - Always consult healthcare professionals
    - Seek emergency care immediately if needed
    """)
    
    st.divider()
    
    if st.button("🔄 Clear Conversation"):
        st.session_state.chat_history = []
        st.session_state.intent_context = IntentContext()
        st.rerun()
    
    st.divider()
    
    # Performance stats
    if st.checkbox("📊 Show Performance Stats"):
        monitor = components["performance_monitor"]
        stats = monitor.get_summary_stats()
        
        if stats:
            st.metric("Avg Entity Accuracy", f"{stats.get('avg_entity_accuracy', 0):.1%}")
            st.metric("Avg Intent Accuracy", f"{stats.get('avg_intent_accuracy', 0):.1%}")
            st.metric("Avg Response Latency", f"{stats.get('avg_latency', 0):.2f}s")

# Main chat area
st.subheader("💬 Chat with Medical Assistant")

# Display chat history
for i, message in enumerate(st.session_state.chat_history):
    if message["role"] == "user":
        with st.chat_message("user"):
            st.write(message["content"])
    else:
        with st.chat_message("assistant"):
            st.write(message["content"])
            if "metadata" in message:
                with st.expander("🔍 Show Details"):
                    st.json(message["metadata"])

# User input
user_input = st.chat_input("Ask your medical question...")

if user_input:
    st.session_state.chat_history.append({
        "role": "user",
        "content": user_input
    })
    
    with st.chat_message("user"):
        st.write(user_input)
    
    # Process query
    with st.spinner("Processing your question..."):
        start_time = time.time()
        
        try:
            # 1. Extract entities
            ner_result = components["ner_pipeline"].process(user_input)
            entities = ner_result["entities"]
            
            # 2. Classify intent
            intent, intent_confidence = components["intent_classifier"].classify(user_input)
            st.session_state.intent_context.add_to_history(user_input, intent, intent_confidence)
            
            # 3. Check safety
            is_safe, safety_score = components["safety_filter"].check_query_safety(user_input)
            
            # 4. Get context
            context = st.session_state.intent_context.get_context_summary()
            
            # 5. Generate response
            response, response_safe, response_confidence = components["response_generator"].generate_response(
                user_input, intent, entities, context
            )
            
            latency = time.time() - start_time
            
            # Display response
            with st.chat_message("assistant"):
                st.write(response)
                
                # Show metadata
                metadata = {
                    "intent": intent,
                    "intent_confidence": f"{intent_confidence:.2%}",
                    "entities_found": len(entities),
                    "processing_latency": f"{latency:.2f}s",
                    "safety_check": "✅ Passed" if is_safe else "⚠️ Flagged"
                }
                
                with st.expander("🔍 Show Details"):
                    st.json(metadata)
            
            # Record to history
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": response,
                "metadata": metadata
            })
            
            # Record performance metrics
            components["performance_monitor"].record_interaction(
                entity_accuracy=ner_result["confidence_avg"],
                intent_accuracy=intent_confidence,
                latency=latency,
                safety_triggered=not is_safe
            )
            
        except Exception as e:
            error_msg = str(e)
            logger.error(f"Processing error: {error_msg}")
            st.error(f"❌ An error occurred: {error_msg}")

# Footer
st.divider()
st.caption("🏥 AI Medical Chatbot | For informational purposes only | Always consult healthcare professionals")
