#!/usr/bin/env python3
"""Setup script for Graph Convolutional Networks project."""

import subprocess
import sys
from pathlib import Path


def run_command(command: str, description: str) -> bool:
    """Run a command and return success status."""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e.stderr}")
        return False


def main():
    """Main setup function."""
    print("🚀 Setting up Graph Convolutional Networks project...")
    
    # Check Python version
    if sys.version_info < (3, 10):
        print("❌ Python 3.10 or higher is required")
        sys.exit(1)
    
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor} detected")
    
    # Install dependencies
    if not run_command("pip install --upgrade pip", "Upgrading pip"):
        sys.exit(1)
    
    if not run_command("pip install -r requirements.txt", "Installing dependencies"):
        sys.exit(1)
    
    # Install development dependencies
    if not run_command("pip install -e .[dev]", "Installing development dependencies"):
        print("⚠️  Development dependencies installation failed, continuing...")
    
    # Setup pre-commit hooks
    if not run_command("pre-commit install", "Setting up pre-commit hooks"):
        print("⚠️  Pre-commit setup failed, continuing...")
    
    # Create necessary directories
    directories = ["data/raw", "data/processed", "checkpoints", "results", "logs", "assets"]
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"📁 Created directory: {directory}")
    
    # Run tests
    if not run_command("python -m pytest tests/ -v", "Running tests"):
        print("⚠️  Some tests failed, but setup continues...")
    
    print("\n🎉 Setup completed successfully!")
    print("\n📋 Next steps:")
    print("1. Train a model: python src/train.py")
    print("2. Launch demo: streamlit run demo/streamlit_app.py")
    print("3. Run evaluation: python scripts/evaluate.py")
    print("4. Explore notebook: jupyter notebook notebooks/quick_start.ipynb")
    print("\n📚 Documentation: README.md")


if __name__ == "__main__":
    main()
