"""Evaluation framework for graph neural networks."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from omegaconf import DictConfig
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch_geometric.data import Data
from torch_geometric.utils import degree, to_networkx

from src.utils.device import get_device


class NodeClassificationEvaluator:
    """Evaluator for node classification tasks."""
    
    def __init__(self, config: DictConfig, device: torch.device):
        """Initialize evaluator.
        
        Args:
            config: Configuration object
            device: Device to use for evaluation
        """
        self.config = config
        self.device = device
        self.metrics = config.evaluation.metrics
        self.results_dir = Path(config.results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
    
    def evaluate(
        self,
        model: nn.Module,
        data: Data,
        save_predictions: bool = True,
        save_embeddings: bool = True,
    ) -> Dict[str, Any]:
        """Evaluate the model.
        
        Args:
            model: Trained model
            data: Graph data
            save_predictions: Whether to save predictions
            save_embeddings: Whether to save embeddings
            
        Returns:
            Dictionary containing evaluation results
        """
        model.eval()
        with torch.no_grad():
            # Get predictions
            logits = model(data.x, data.edge_index)
            predictions = logits.argmax(dim=1)
            probabilities = torch.softmax(logits, dim=1)
            
            # Get embeddings if available
            embeddings = None
            if hasattr(model, 'get_embeddings'):
                embeddings = model.get_embeddings(data.x, data.edge_index)
        
        # Calculate metrics for each split
        results = {}
        
        for split in ['train', 'val', 'test']:
            mask = getattr(data, f'{split}_mask')
            if mask.sum() > 0:
                split_results = self._calculate_metrics(
                    data.y[mask],
                    predictions[mask],
                    probabilities[mask],
                )
                results[f'{split}_metrics'] = split_results
        
        # Overall results
        overall_results = self._calculate_metrics(
            data.y,
            predictions,
            probabilities,
        )
        results['overall_metrics'] = overall_results
        
        # Additional analysis
        if self.config.evaluation.degree_analysis:
            results['degree_analysis'] = self._analyze_by_degree(
                data, predictions, data.y
            )
        
        # Save results
        if save_predictions:
            self._save_predictions(predictions, probabilities, data.y)
        
        if save_embeddings and embeddings is not None:
            self._save_embeddings(embeddings, data.y)
        
        # Save results to JSON
        self._save_results(results)
        
        return results
    
    def _calculate_metrics(
        self,
        y_true: torch.Tensor,
        y_pred: torch.Tensor,
        y_prob: torch.Tensor,
    ) -> Dict[str, float]:
        """Calculate evaluation metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_prob: Predicted probabilities
            
        Returns:
            Dictionary containing metrics
        """
        y_true_np = y_true.cpu().numpy()
        y_pred_np = y_pred.cpu().numpy()
        y_prob_np = y_prob.cpu().numpy()
        
        metrics = {}
        
        if 'accuracy' in self.metrics:
            metrics['accuracy'] = accuracy_score(y_true_np, y_pred_np)
        
        if 'f1_micro' in self.metrics:
            metrics['f1_micro'] = f1_score(y_true_np, y_pred_np, average='micro')
        
        if 'f1_macro' in self.metrics:
            metrics['f1_macro'] = f1_score(y_true_np, y_pred_np, average='macro')
        
        if 'precision_macro' in self.metrics:
            metrics['precision_macro'] = precision_score(y_true_np, y_pred_np, average='macro')
        
        if 'recall_macro' in self.metrics:
            metrics['recall_macro'] = recall_score(y_true_np, y_pred_np, average='macro')
        
        if 'roc_auc' in self.metrics:
            try:
                # Handle multi-class case
                if y_prob_np.shape[1] > 2:
                    metrics['roc_auc'] = roc_auc_score(
                        y_true_np, y_prob_np, multi_class='ovr', average='macro'
                    )
                else:
                    metrics['roc_auc'] = roc_auc_score(y_true_np, y_prob_np[:, 1])
            except ValueError:
                metrics['roc_auc'] = 0.0
        
        return metrics
    
    def _analyze_by_degree(
        self,
        data: Data,
        predictions: torch.Tensor,
        y_true: torch.Tensor,
    ) -> Dict[str, Any]:
        """Analyze performance by node degree.
        
        Args:
            data: Graph data
            predictions: Model predictions
            y_true: True labels
            
        Returns:
            Dictionary containing degree analysis
        """
        # Calculate node degrees
        node_degrees = degree(data.edge_index[0], num_nodes=data.num_nodes)
        
        # Bin nodes by degree
        degree_bins = torch.quantile(node_degrees, torch.tensor([0.25, 0.5, 0.75]))
        
        bin_labels = ['low', 'medium', 'high', 'very_high']
        bin_results = {}
        
        for i, (low, high) in enumerate(zip([0] + degree_bins.tolist(), degree_bins.tolist() + [float('inf')])):
            mask = (node_degrees >= low) & (node_degrees < high)
            if mask.sum() > 0:
                bin_acc = (predictions[mask] == y_true[mask]).float().mean().item()
                bin_results[bin_labels[i]] = {
                    'accuracy': bin_acc,
                    'count': mask.sum().item(),
                    'avg_degree': node_degrees[mask].float().mean().item(),
                }
        
        return bin_results
    
    def _save_predictions(
        self,
        predictions: torch.Tensor,
        probabilities: torch.Tensor,
        y_true: torch.Tensor,
    ) -> None:
        """Save predictions to file.
        
        Args:
            predictions: Model predictions
            probabilities: Predicted probabilities
            y_true: True labels
        """
        results_df = pd.DataFrame({
            'node_id': range(len(predictions)),
            'true_label': y_true.cpu().numpy(),
            'predicted_label': predictions.cpu().numpy(),
            'confidence': probabilities.max(dim=1)[0].cpu().numpy(),
        })
        
        # Add probability columns
        for i in range(probabilities.shape[1]):
            results_df[f'prob_class_{i}'] = probabilities[:, i].cpu().numpy()
        
        results_df.to_csv(self.results_dir / 'predictions.csv', index=False)
    
    def _save_embeddings(
        self,
        embeddings: torch.Tensor,
        y_true: torch.Tensor,
    ) -> None:
        """Save embeddings to file.
        
        Args:
            embeddings: Node embeddings
            y_true: True labels
        """
        embeddings_df = pd.DataFrame(embeddings.cpu().numpy())
        embeddings_df['label'] = y_true.cpu().numpy()
        embeddings_df.to_csv(self.results_dir / 'embeddings.csv', index=False)
    
    def _save_results(self, results: Dict[str, Any]) -> None:
        """Save results to JSON file.
        
        Args:
            results: Evaluation results
        """
        # Convert numpy types to Python types for JSON serialization
        def convert_types(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_types(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_types(item) for item in obj]
            else:
                return obj
        
        results_serializable = convert_types(results)
        
        with open(self.results_dir / 'evaluation_results.json', 'w') as f:
            json.dump(results_serializable, f, indent=2)
    
    def create_leaderboard(self, model_results: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
        """Create a model leaderboard.
        
        Args:
            model_results: Dictionary mapping model names to results
            
        Returns:
            DataFrame containing leaderboard
        """
        leaderboard_data = []
        
        for model_name, results in model_results.items():
            row = {'model': model_name}
            
            # Add test metrics
            if 'test_metrics' in results:
                for metric, value in results['test_metrics'].items():
                    row[f'test_{metric}'] = value
            
            # Add validation metrics
            if 'val_metrics' in results:
                for metric, value in results['val_metrics'].items():
                    row[f'val_{metric}'] = value
            
            leaderboard_data.append(row)
        
        leaderboard_df = pd.DataFrame(leaderboard_data)
        
        # Sort by test accuracy
        if 'test_accuracy' in leaderboard_df.columns:
            leaderboard_df = leaderboard_df.sort_values('test_accuracy', ascending=False)
        
        # Save leaderboard
        leaderboard_df.to_csv(self.results_dir / 'leaderboard.csv', index=False)
        
        return leaderboard_df
