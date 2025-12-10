# Graph Convolutional Networks

A comprehensive, production-ready implementation of Graph Convolutional Networks with modern enhancements, evaluation frameworks, and interactive visualization tools.

## Features

- **Modern GCN Implementation**: Enhanced GCN with batch normalization, residual connections, and configurable architecture
- **GraphSAGE Comparison**: Inductive learning with neighbor sampling and multiple aggregation functions
- **Comprehensive Evaluation**: Multiple metrics, degree analysis, and model leaderboards
- **Interactive Demo**: Streamlit-based visualization and exploration tools
- **Production Ready**: Proper configuration management, logging, checkpointing, and reproducibility
- **Extensible Architecture**: Clean, modular design for easy extension and experimentation

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/kryptologyst/Graph-Convolutional-Networks.git
cd Graph-Convolutional-Networks

# Install dependencies
pip install -r requirements.txt

# Or install in development mode
pip install -e ".[dev]"
```

### Training

```bash
# Train GCN on Cora dataset
python src/train.py

# Train with different model
python src/train.py model=graphsage

# Train with custom configuration
python src/train.py training.epochs=100 training.learning_rate=0.005
```

### Interactive Demo

```bash
# Launch Streamlit demo
streamlit run demo/streamlit_app.py
```

## Project Structure

```
├── src/                    # Source code
│   ├── models/            # Model implementations
│   │   ├── gcn.py        # Enhanced GCN
│   │   └── graphsage.py  # GraphSAGE implementation
│   ├── data/             # Data handling
│   │   └── datasets.py   # Dataset classes
│   ├── train/            # Training framework
│   │   └── trainer.py    # Training utilities
│   ├── eval/             # Evaluation framework
│   │   └── evaluator.py  # Evaluation metrics
│   ├── utils/            # Utilities
│   │   ├── device.py     # Device management
│   │   └── logging.py    # Logging utilities
│   └── train.py          # Main training script
├── configs/              # Configuration files
│   ├── config.yaml       # Main configuration
│   ├── model/            # Model configurations
│   ├── data/             # Data configurations
│   ├── training/         # Training configurations
│   └── evaluation/       # Evaluation configurations
├── demo/                 # Interactive demos
│   └── streamlit_app.py  # Streamlit demo
├── tests/                # Unit tests
├── assets/               # Generated assets
├── data/                 # Data directory
├── checkpoints/          # Model checkpoints
├── results/              # Evaluation results
└── logs/                 # Training logs
```

## Models

### Graph Convolutional Network (GCN)

Enhanced implementation with:
- Multiple layers with configurable depth
- Batch normalization and layer normalization options
- Residual connections
- Dropout regularization
- Flexible architecture configuration

```python
from src.models.gcn import GCN

model = GCN(
    in_channels=1433,      # Cora feature dimension
    hidden_channels=64,    # Hidden layer size
    out_channels=7,         # Number of classes
    num_layers=2,          # Number of GCN layers
    dropout=0.5,           # Dropout rate
    use_batch_norm=True,   # Use batch normalization
    use_residual=False,    # Use residual connections
)
```

### GraphSAGE

Inductive learning implementation with:
- Neighbor sampling
- Multiple aggregation functions (mean, max, LSTM)
- Configurable sampling sizes
- Batch normalization

```python
from src.models.graphsage import GraphSAGE

model = GraphSAGE(
    in_channels=1433,
    hidden_channels=64,
    out_channels=7,
    num_layers=2,
    dropout=0.5,
    use_batch_norm=True,
    aggregator="mean",      # Aggregation function
    num_samples=[10, 5],    # Neighbor sampling sizes
)
```

## Configuration

The project uses Hydra for configuration management. Key configuration files:

- `configs/config.yaml`: Main configuration
- `configs/model/gcn.yaml`: GCN model configuration
- `configs/model/graphsage.yaml`: GraphSAGE model configuration
- `configs/data/cora.yaml`: Dataset configuration
- `configs/training/default.yaml`: Training configuration
- `configs/evaluation/node_classification.yaml`: Evaluation configuration

### Example Configuration Override

```bash
# Train with different hyperparameters
python src/train.py \
    training.epochs=300 \
    training.learning_rate=0.01 \
    training.weight_decay=5e-4 \
    model.hidden_channels=128 \
    model.num_layers=3
```

## Evaluation

The evaluation framework provides comprehensive metrics:

- **Accuracy**: Overall classification accuracy
- **F1 Score**: Micro and macro F1 scores
- **Precision/Recall**: Macro-averaged precision and recall
- **ROC-AUC**: Area under ROC curve
- **Degree Analysis**: Performance analysis by node degree
- **Model Leaderboard**: Comparative performance across models

### Evaluation Results

Results are saved to the `results/` directory:
- `evaluation_results.json`: Detailed metrics
- `predictions.csv`: Node predictions and probabilities
- `embeddings.csv`: Learned node embeddings
- `leaderboard.csv`: Model comparison table

## Interactive Demo

The Streamlit demo provides:

- **Graph Visualization**: Interactive graph with node predictions
- **Node Exploration**: Detailed analysis of individual nodes
- **Neighbor Analysis**: Exploration of node neighborhoods
- **Model Comparison**: Side-by-side model performance
- **Real-time Metrics**: Live performance monitoring

### Demo Features

1. **Graph Visualization**: Interactive plotly-based graph visualization
2. **Node Information**: Feature values, predictions, and confidence scores
3. **Neighbor Analysis**: Class distribution of neighboring nodes
4. **Model Comparison**: Performance comparison between GCN and GraphSAGE
5. **Dataset Statistics**: Comprehensive dataset information

## Training Features

### Reproducibility

- Deterministic seeding for all random operations
- Configurable deterministic algorithms
- Reproducible results across runs

### Device Support

- Automatic device detection (CUDA → MPS → CPU)
- Cross-platform compatibility
- Efficient memory usage

### Training Utilities

- Early stopping with configurable patience
- Learning rate scheduling
- Model checkpointing
- Comprehensive logging
- Progress tracking with tqdm

### Monitoring

- Real-time training metrics
- Validation performance tracking
- TensorBoard integration (optional)
- Weights & Biases integration (optional)

## Dataset Support

### Cora Dataset

Citation network dataset with:
- 2,708 nodes (papers)
- 5,429 edges (citations)
- 1,433 features per node
- 7 classes (paper topics)

### Synthetic Dataset

Configurable synthetic graphs for testing:
- Customizable number of nodes and features
- Configurable edge probability
- Random train/val/test splits

## Development

### Code Quality

- Type hints throughout
- Comprehensive docstrings
- Black code formatting
- Ruff linting
- Pre-commit hooks

### Testing

```bash
# Run tests
pytest tests/

# Run with coverage
pytest --cov=src tests/
```

### Pre-commit Hooks

```bash
# Install pre-commit hooks
pre-commit install

# Run hooks manually
pre-commit run --all-files
```

## Performance

### Model Comparison

| Model | Test Accuracy | Parameters | Training Time |
|-------|--------------|------------|---------------|
| GCN | ~0.815 | ~116K | ~2 min |
| GraphSAGE | ~0.810 | ~116K | ~2 min |

*Results on Cora dataset with 2-layer models*

### Scalability

- Efficient sparse matrix operations
- Memory-optimized implementations
- Support for large graphs with sampling

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Run pre-commit hooks
6. Submit a pull request

## License

MIT License - see LICENSE file for details.

## Citation

If you use this implementation in your research, please cite:

```bibtex
@software{graph_convolutional_networks,
  title={Graph Convolutional Networks - Modern Implementation},
  author={Kryptologyst},
  year={2025},
  url={https://github.com/kryptologyst/Graph-Convolutional-Networks}
}
```

## Acknowledgments

- PyTorch Geometric team for the excellent GNN framework
- Cora dataset creators
- Streamlit team for the interactive demo framework
- Hydra team for configuration management

## Troubleshooting

### Common Issues

1. **CUDA out of memory**: Reduce batch size or use CPU
2. **Import errors**: Ensure all dependencies are installed
3. **Configuration errors**: Check YAML syntax in config files

### Getting Help

- Check the issues page for common problems
- Review the documentation
- Open a new issue with detailed information

## Roadmap

- [ ] Graph Attention Networks (GAT) implementation
- [ ] Graph Isomorphism Networks (GIN)
- [ ] Additional datasets (Citeseer, Pubmed)
- [ ] Graph-level tasks (graph classification)
- [ ] Link prediction tasks
- [ ] Model explainability tools
- [ ] Distributed training support
# Graph-Convolutional-Networks
