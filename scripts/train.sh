#!/bin/bash

# Graph Convolutional Networks - Training Scripts
# This script provides convenient commands for training and evaluation

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Function to check if command exists
command_exists() {
    command -v "$1" >/dev/null 2>&1
}

# Function to setup environment
setup_environment() {
    print_status "Setting up environment..."
    
    # Check Python version
    if ! command_exists python3; then
        print_error "Python 3 is not installed"
        exit 1
    fi
    
    # Check if virtual environment exists
    if [ ! -d "venv" ]; then
        print_status "Creating virtual environment..."
        python3 -m venv venv
    fi
    
    # Activate virtual environment
    source venv/bin/activate
    
    # Install dependencies
    print_status "Installing dependencies..."
    pip install --upgrade pip
    pip install -r requirements.txt
    
    print_success "Environment setup complete"
}

# Function to train GCN model
train_gcn() {
    print_status "Training GCN model..."
    python src/train.py model=gcn
    print_success "GCN training completed"
}

# Function to train GraphSAGE model
train_graphsage() {
    print_status "Training GraphSAGE model..."
    python src/train.py model=graphsage
    print_success "GraphSAGE training completed"
}

# Function to train both models
train_all() {
    print_status "Training all models..."
    train_gcn
    train_graphsage
    print_success "All models trained"
}

# Function to run evaluation
evaluate() {
    print_status "Running evaluation..."
    python scripts/evaluate.py
    print_success "Evaluation completed"
}

# Function to launch demo
launch_demo() {
    print_status "Launching Streamlit demo..."
    if command_exists streamlit; then
        streamlit run demo/streamlit_app.py
    else
        print_error "Streamlit is not installed. Please install it first."
        exit 1
    fi
}

# Function to run tests
run_tests() {
    print_status "Running tests..."
    if command_exists pytest; then
        pytest tests/ -v
        print_success "Tests completed"
    else
        print_error "pytest is not installed. Please install it first."
        exit 1
    fi
}

# Function to format code
format_code() {
    print_status "Formatting code..."
    if command_exists black; then
        black src/ tests/ demo/
        print_success "Code formatted"
    else
        print_error "black is not installed. Please install it first."
        exit 1
    fi
}

# Function to lint code
lint_code() {
    print_status "Linting code..."
    if command_exists ruff; then
        ruff check src/ tests/ demo/
        print_success "Code linted"
    else
        print_error "ruff is not installed. Please install it first."
        exit 1
    fi
}

# Function to clean up
clean() {
    print_status "Cleaning up..."
    rm -rf __pycache__/
    rm -rf src/__pycache__/
    rm -rf tests/__pycache__/
    rm -rf demo/__pycache__/
    rm -rf .pytest_cache/
    rm -rf logs/
    rm -rf checkpoints/
    rm -rf results/
    print_success "Cleanup completed"
}

# Function to show help
show_help() {
    echo "Graph Convolutional Networks - Training Scripts"
    echo ""
    echo "Usage: $0 [COMMAND]"
    echo ""
    echo "Commands:"
    echo "  setup       Setup environment and install dependencies"
    echo "  train-gcn   Train GCN model"
    echo "  train-sage  Train GraphSAGE model"
    echo "  train-all   Train all models"
    echo "  evaluate    Run evaluation"
    echo "  demo        Launch Streamlit demo"
    echo "  test        Run tests"
    echo "  format      Format code with black"
    echo "  lint        Lint code with ruff"
    echo "  clean       Clean up temporary files"
    echo "  help        Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0 setup"
    echo "  $0 train-gcn"
    echo "  $0 demo"
}

# Main script logic
case "${1:-help}" in
    setup)
        setup_environment
        ;;
    train-gcn)
        train_gcn
        ;;
    train-sage)
        train_graphsage
        ;;
    train-all)
        train_all
        ;;
    evaluate)
        evaluate
        ;;
    demo)
        launch_demo
        ;;
    test)
        run_tests
        ;;
    format)
        format_code
        ;;
    lint)
        lint_code
        ;;
    clean)
        clean
        ;;
    help|--help|-h)
        show_help
        ;;
    *)
        print_error "Unknown command: $1"
        show_help
        exit 1
        ;;
esac
