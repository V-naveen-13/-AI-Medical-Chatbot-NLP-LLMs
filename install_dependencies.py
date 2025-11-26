import subprocess
import sys
import shutil
import os

def upgrade_pip() -> bool:
    """Upgrade pip to latest version"""
    print("🔄 Upgrading pip...\n")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", "pip"])
        print("✅ pip upgraded successfully\n")
        return True
    except subprocess.CalledProcessError as e:
        print(f"⚠️  pip upgrade failed (non-critical): {e}\n")
        return False

def install_package(package_name: str, pip_name: str = None, retry: int = 2) -> bool:
    """Install a single package with retry logic (no longer silencing output)"""
    pip_name = pip_name or package_name
    print(f"📦 Installing {package_name} (pip package: {pip_name})...")
    
    for attempt in range(1, retry + 1):
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", pip_name])
            print(f"✅ {package_name} installed successfully\n")
            return True
        except subprocess.CalledProcessError as e:
            print(f"   ⚠️  Attempt {attempt} failed: {e}")
            if attempt < retry:
                print("   Retrying...\n")
            else:
                print(f"❌ Failed to install {package_name} after {retry} attempts\n")
    return False

def download_spacy_model() -> bool:
    """
    Download required spaCy medical model used by the project (en_core_sci_md).
    Tries SciSpaCy model wheel first (recommended). On Windows without conda,
    avoid attempting to pip-build spaCy (requires MSVC/clang) and present guidance.
    """
    print("📥 Installing SciSpaCy and en_core_sci_md model (recommended for medical NER)...")

    # Prefer scispacy wheel first (pure python wheel)
    if not install_package("scispacy", "scispacy", retry=2):
        print("⚠️  scispacy installation failed; will fall back to generic spaCy model.")
    else:
        # Updated URL for a valid scispaCy model (en_core_sci_sm v0.5.1)
        scispacy_wheel_url = (
            "https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/"
            "v0.5.1/en_core_sci_sm-0.5.1.tar.gz"
        )
        print(f"📥 Installing en_core_sci_sm from URL: {scispacy_wheel_url}")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", scispacy_wheel_url])
            print("✅ en_core_sci_sm installed successfully\n")
            # Set the model in config to the one we just installed
            update_config_model("en_core_sci_sm")
            return True
        except subprocess.CalledProcessError as e:
            print(f"⚠️  Failed to install scispaCy model wheel: {e}\n")

    # If running on Windows, avoid pip building spaCy from source if conda not available.
    is_windows = os.name == "nt"
    if is_windows and not is_conda_available():
        print("\n⚠️ Detected Windows without 'conda' on PATH.")
        print("Installing spaCy via pip on Windows may require Microsoft Visual C++ Build Tools.")
        print("Recommended options:")
        print("  1) Install Miniconda/Anaconda and run (preferred):")
        print("       conda create -n myenv python=3.10")
        print("       conda activate myenv")
        print("       conda install -c conda-forge spacy scispacy")
        print("       python -m spacy download en_core_web_sm")
        print("  2) Or install Microsoft Visual C++ Build Tools and retry pip install:")
        print("       https://visualstudio.microsoft.com/visual-cpp-build-tools/")
        print("       python -m pip install --upgrade pip setuptools wheel")
        print("       python -m pip install spacy")
        print("       python -m spacy download en_core_web_sm\n")
        return False

    # Fallback: try installing standard spaCy and the small English model
    print("📥 Falling back to installing spaCy and en_core_web_sm (reduced NER capability)...")
    if not install_package("spacy", "spacy", retry=2):
        print("❌ spaCy install failed\n")
        return False

    try:
        subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
        print("✅ spaCy model en_core_web_sm downloaded successfully\n")
        return True
    except subprocess.CalledProcessError as e:
        print(f"⚠️  spaCy model download failed: {e}\n")
        return False

def verify_installations() -> bool:
    """Verify all critical packages are installed"""
    print("\n🔍 Verifying installations...\n")
    required_packages = {
        'spacy': 'spaCy',
        'torch': 'PyTorch',
        'transformers': 'Transformers',
        'sklearn': 'scikit-learn',
        'pandas': 'Pandas',
        'numpy': 'NumPy',
        'openai': 'OpenAI',
        'streamlit': 'Streamlit'
    }
    
    failed_packages = []
    
    for import_name, display_name in required_packages.items():
        try:
            __import__(import_name)
            print(f"✅ {display_name}")
        except ImportError:
            print(f"❌ {display_name}")
            failed_packages.append(display_name)
    
    return len(failed_packages) == 0

def is_conda_available() -> bool:
    """Return True if 'conda' is available on the user's PATH."""
    return shutil.which("conda") is not None

def print_conda_guidance():
    """If conda isn't available, print brief actionable guidance."""
    if is_conda_available():
        return
    print("\n⚠️  'conda' was not found on your PATH.")
    print("If you intended to use conda environments, either install Miniconda/Anaconda or initialize conda for your shell.")
    print("Options:")
    print(" - Install Miniconda: https://docs.conda.io/en/latest/miniconda.html")
    print(" - Use a venv instead: python -m venv .venv  &&  .\\.venv\\Scripts\\activate  (Windows) or source .venv/bin/activate (Unix)")
    print(" - Or run this installer directly with your system Python (no conda required)\n")

def update_config_model(model_name: str):
    """Dynamically update the SPACY_MODEL in config.py"""
    config_path = 'config.py'
    try:
        with open(config_path, 'r') as f:
            lines = f.readlines()
        
        with open(config_path, 'w') as f:
            for line in lines:
                if 'SPACY_MODEL: str =' in line:
                    f.write(f'    SPACY_MODEL: str = "{model_name}"\n')
                    print(f"✅ Updated '{config_path}' to use model: {model_name}")
                else:
                    f.write(line)
    except Exception as e:
        print(f"⚠️ Could not automatically update '{config_path}': {e}")
        print(f"Please manually set SPACY_MODEL to '{model_name}' in '{config_path}'.")


def main():
    """Main installation routine"""
    print("\n" + "=" * 70)
    print("🏥 AI Medical Chatbot - Dependency Installation")
    print("=" * 70 + "\n")
    
    # Helpful guidance if user ran 'conda' but it's not available
    print_conda_guidance()
    
    # Upgrade pip
    upgrade_pip()
    
    # Core dependencies (in order of importance)
    packages = [
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("torch", "torch"),
        ("scikit-learn", "scikit-learn"),
        ("transformers", "transformers"),
        ("spacy", "spacy"),
        ("scispacy", "scispacy"),
        ("openai", "openai"),
        ("requests", "requests"),
        ("streamlit", "streamlit"),
        ("datasets", "datasets"),
        ("python-dotenv", "python-dotenv"),
        ("pydantic", "pydantic"),
    ]
    
    print("📋 Installing core packages...\n")
    failed_packages = []
    
    for package_name, pip_name in packages:
        if not install_package(package_name, pip_name):
            failed_packages.append(package_name)
    
    # Download spaCy model (optional)
    print("📚 Downloading additional models...\n")
    download_spacy_model()
    
    # Verify installations
    if not verify_installations():
        print("\n⚠️  Some packages failed to install. Retrying critical packages...\n")
        critical = [("torch", "torch"), ("transformers", "transformers"), ("spacy", "spacy")]
        for pkg_name, pip_name in critical:
            if pkg_name in failed_packages:
                install_package(pkg_name, pip_name, retry=3)
    
    # Summary
    print("\n" + "=" * 70)
    if verify_installations():
        print("✅ All critical dependencies installed successfully!")
        print("\n🚀 You can now run the chatbot:")
        print("   streamlit run ui/streamlit_app.py")
        print('   (If your path contains spaces, try: streamlit run "ui/streamlit_app.py")')
    else:
        print("⚠️  Some dependencies could not be installed.")
        print("\nManual installation options:")
        print("1. Check your internet connection")
        print("2. Try updating pip: python -m pip install --upgrade pip")
        print("3. Check Python version (3.8+ required)")
        print("4. Run with administrator privileges")
    print("=" * 70 + "\n")

if __name__ == "__main__":
    main()
