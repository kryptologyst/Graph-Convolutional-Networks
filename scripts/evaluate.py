"""Evaluation script for comparing models."""

import json
import torch
from pathlib import Path
from typing import Dict, Any

from src.data.datasets import CoraDataset
from src.models.gcn import GCN
from src.models.graphsage import GraphSAGE
from src.eval.evaluator import NodeClassificationEvaluator
from src.utils.device import get_device, set_seed
from omegaconf import DictConfig


def evaluate_model(model_name: str, model: torch.nn.Module, data, config: DictConfig, device: torch.device) -> Dict[str, Any]:
    """Evaluate a single model.
    
    Args:
        model_name: Name of the model
        model: Model instance
        data: Graph data
        config: Configuration
        device: Device to use
        
    Returns:
        Evaluation results
    """
    print(f"Evaluating {model_name}...")
    
    # Initialize evaluator
    evaluator = NodeClassificationEvaluator(config, device)
    
    # Evaluate model
    results = evaluator.evaluate(
        model,
        data,
        save_predictions=True,
        save_embeddings=True,
    )
    
    return results


def main():
    """Main evaluation function."""
    # Setup
    device = get_device("auto")
    set_seed(42)
    
    # Load dataset
    dataset = CoraDataset()
    data = dataset.data.to(device)
    
    # Create configuration
    config = DictConfig({
        'evaluation': {
            'metrics': ['accuracy', 'f1_micro', 'f1_macro', 'roc_auc'],
            'degree_analysis': True,
            'save_predictions': True,
            'compute_embeddings': True,
        },
        'results_dir': 'results',
    })
    
    # Create models
    models = {
        'GCN': GCN(
            in_channels=dataset.num_features,
            hidden_channels=64,
            out_channels=dataset.num_classes,
            num_layers=2,
            dropout=0.5,
            use_batch_norm=True,
        ),
        'GraphSAGE': GraphSAGE(
            in_channels=dataset.num_features,
            hidden_channels=64,
            out_channels=dataset.num_classes,
            num_layers=2,
            dropout=0.5,
            use_batch_norm=True,
        ),
    }
    
    # Evaluate all models
    all_results = {}
    
    for model_name, model in models.items():
        model = model.to(device)
        model.eval()
        
        # Get predictions
        with torch.no_grad():
            logits = model(data.x, data.edge_index)
            predictions = logits.argmax(dim=1)
        
        # Calculate test accuracy
        test_acc = (predictions[data.test_mask] == data.y[data.test_mask]).float().mean().item()
        
        # Store results
        all_results[model_name] = {
            'test_accuracy': test_acc,
            'model_type': model_name,
        }
        
        print(f"{model_name} Test Accuracy: {test_acc:.4f}")
    
    # Create leaderboard
    evaluator = NodeClassificationEvaluator(config, device)
    leaderboard = evaluator.create_leaderboard(all_results)
    
    print("\nModel Leaderboard:")
    print(leaderboard.to_string(index=False))
    
    # Save results
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    
    with open(results_dir / "model_comparison.json", "w") as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\nResults saved to {results_dir}")


if __name__ == "__main__":
    main()
