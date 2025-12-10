"""Unit tests for the Graph Convolutional Networks project."""

import pytest
import torch
import numpy as np
from pathlib import Path

from src.models.gcn import GCN, GCNLayer
from src.models.graphsage import GraphSAGE
from src.data.datasets import CoraDataset, create_synthetic_dataset
from src.utils.device import get_device, set_seed, count_parameters
from src.eval.evaluator import NodeClassificationEvaluator


class TestGCN:
    """Test cases for GCN model."""
    
    def test_gcn_layer_forward(self):
        """Test GCN layer forward pass."""
        layer = GCNLayer(
            in_channels=10,
            out_channels=20,
            dropout=0.1,
            use_batch_norm=True,
        )
        
        x = torch.randn(100, 10)
        edge_index = torch.randint(0, 100, (2, 200))
        
        output = layer(x, edge_index)
        
        assert output.shape == (100, 20)
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()
    
    def test_gcn_model_forward(self):
        """Test GCN model forward pass."""
        model = GCN(
            in_channels=10,
            hidden_channels=20,
            out_channels=5,
            num_layers=2,
            dropout=0.1,
        )
        
        x = torch.randn(100, 10)
        edge_index = torch.randint(0, 100, (2, 200))
        
        output = model(x, edge_index)
        
        assert output.shape == (100, 5)
        assert torch.allclose(output.sum(dim=1), torch.ones(100), atol=1e-6)  # log_softmax
        assert not torch.isnan(output).any()
    
    def test_gcn_embeddings(self):
        """Test GCN embeddings extraction."""
        model = GCN(
            in_channels=10,
            hidden_channels=20,
            out_channels=5,
            num_layers=2,
        )
        
        x = torch.randn(100, 10)
        edge_index = torch.randint(0, 100, (2, 200))
        
        embeddings = model.get_embeddings(x, edge_index)
        
        assert embeddings.shape == (100, 20)
        assert not torch.isnan(embeddings).any()
    
    def test_gcn_reset_parameters(self):
        """Test GCN parameter reset."""
        model = GCN(
            in_channels=10,
            hidden_channels=20,
            out_channels=5,
            num_layers=2,
        )
        
        # Get initial parameters
        initial_params = [p.clone() for p in model.parameters()]
        
        # Reset parameters
        model.reset_parameters()
        
        # Check that parameters changed
        for initial, current in zip(initial_params, model.parameters()):
            assert not torch.allclose(initial, current)


class TestGraphSAGE:
    """Test cases for GraphSAGE model."""
    
    def test_graphsage_forward(self):
        """Test GraphSAGE forward pass."""
        model = GraphSAGE(
            in_channels=10,
            hidden_channels=20,
            out_channels=5,
            num_layers=2,
            dropout=0.1,
        )
        
        x = torch.randn(100, 10)
        edge_index = torch.randint(0, 100, (2, 200))
        
        output = model(x, edge_index)
        
        assert output.shape == (100, 5)
        assert torch.allclose(output.sum(dim=1), torch.ones(100), atol=1e-6)
        assert not torch.isnan(output).any()
    
    def test_graphsage_embeddings(self):
        """Test GraphSAGE embeddings extraction."""
        model = GraphSAGE(
            in_channels=10,
            hidden_channels=20,
            out_channels=5,
            num_layers=2,
        )
        
        x = torch.randn(100, 10)
        edge_index = torch.randint(0, 100, (2, 200))
        
        embeddings = model.get_embeddings(x, edge_index)
        
        assert embeddings.shape == (100, 20)
        assert not torch.isnan(embeddings).any()


class TestDatasets:
    """Test cases for dataset classes."""
    
    def test_cora_dataset(self):
        """Test Cora dataset loading."""
        dataset = CoraDataset(
            root="test_data",
            download=False,  # Don't download for tests
        )
        
        # Test properties
        assert hasattr(dataset, 'num_features')
        assert hasattr(dataset, 'num_classes')
        assert hasattr(dataset, 'num_nodes')
        assert hasattr(dataset, 'num_edges')
        
        # Test data structure
        data = dataset.data
        assert hasattr(data, 'x')
        assert hasattr(data, 'edge_index')
        assert hasattr(data, 'y')
        assert hasattr(data, 'train_mask')
        assert hasattr(data, 'val_mask')
        assert hasattr(data, 'test_mask')
    
    def test_synthetic_dataset(self):
        """Test synthetic dataset creation."""
        data = create_synthetic_dataset(
            num_nodes=100,
            num_features=10,
            num_classes=3,
            edge_prob=0.1,
            seed=42,
        )
        
        assert data.num_nodes == 100
        assert data.x.shape == (100, 10)
        assert data.y.shape == (100,)
        assert data.edge_index.shape[0] == 2
        assert data.train_mask.sum() > 0
        assert data.val_mask.sum() > 0
        assert data.test_mask.sum() > 0


class TestUtils:
    """Test cases for utility functions."""
    
    def test_get_device(self):
        """Test device detection."""
        device = get_device("cpu")
        assert device.type == "cpu"
        
        device = get_device("auto")
        assert device.type in ["cpu", "cuda", "mps"]
    
    def test_set_seed(self):
        """Test random seed setting."""
        set_seed(42)
        
        # Generate some random numbers
        torch_rand = torch.rand(10)
        np_rand = np.random.rand(10)
        
        # Reset seed and generate again
        set_seed(42)
        torch_rand2 = torch.rand(10)
        np_rand2 = np.random.rand(10)
        
        # Should be identical
        assert torch.allclose(torch_rand, torch_rand2)
        assert np.allclose(np_rand, np_rand2)
    
    def test_count_parameters(self):
        """Test parameter counting."""
        model = GCN(
            in_channels=10,
            hidden_channels=20,
            out_channels=5,
            num_layers=2,
        )
        
        param_count = count_parameters(model)
        assert param_count > 0
        assert isinstance(param_count, int)


class TestEvaluator:
    """Test cases for evaluator."""
    
    def test_evaluator_initialization(self):
        """Test evaluator initialization."""
        from omegaconf import DictConfig
        
        config = DictConfig({
            'evaluation': {
                'metrics': ['accuracy', 'f1_macro'],
                'degree_analysis': True,
            },
            'results_dir': 'test_results',
        })
        
        device = get_device("cpu")
        evaluator = NodeClassificationEvaluator(config, device)
        
        assert evaluator.metrics == ['accuracy', 'f1_macro']
        assert evaluator.results_dir == Path('test_results')
    
    def test_metrics_calculation(self):
        """Test metrics calculation."""
        from omegaconf import DictConfig
        
        config = DictConfig({
            'evaluation': {
                'metrics': ['accuracy', 'f1_macro'],
                'degree_analysis': False,
            },
            'results_dir': 'test_results',
        })
        
        device = get_device("cpu")
        evaluator = NodeClassificationEvaluator(config, device)
        
        # Create test data
        y_true = torch.tensor([0, 1, 2, 0, 1])
        y_pred = torch.tensor([0, 1, 2, 0, 1])  # Perfect predictions
        y_prob = torch.softmax(torch.randn(5, 3), dim=1)
        
        metrics = evaluator._calculate_metrics(y_true, y_pred, y_prob)
        
        assert 'accuracy' in metrics
        assert 'f1_macro' in metrics
        assert metrics['accuracy'] == 1.0  # Perfect accuracy


if __name__ == "__main__":
    pytest.main([__file__])
