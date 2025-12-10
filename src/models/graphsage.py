"""GraphSAGE implementation for inductive learning."""

from typing import List, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from torch_geometric.nn.norm import BatchNorm, LayerNorm


class GraphSAGE(nn.Module):
    """GraphSAGE implementation with configurable aggregators.
    
    GraphSAGE (Graph Sample and Aggregate) is designed for inductive learning
    on large graphs. It samples neighbors and aggregates their features using
    various aggregation functions.
    """
    
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        dropout: float = 0.5,
        use_batch_norm: bool = True,
        use_residual: bool = False,
        aggregator: str = "mean",
        num_samples: Optional[List[int]] = None,
    ):
        """Initialize GraphSAGE model.
        
        Args:
            in_channels: Input feature dimension
            hidden_channels: Hidden feature dimension
            out_channels: Output feature dimension
            num_layers: Number of SAGE layers
            dropout: Dropout rate
            use_batch_norm: Whether to use batch normalization
            use_residual: Whether to use residual connections
            aggregator: Aggregation function ('mean', 'max', 'lstm')
            num_samples: Number of neighbors to sample per layer
        """
        super().__init__()
        
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.aggregator = aggregator
        
        # Default sampling sizes
        if num_samples is None:
            num_samples = [10, 5]  # Default sampling sizes
        
        # Ensure we have enough sampling sizes
        if len(num_samples) < num_layers:
            num_samples.extend([5] * (num_layers - len(num_samples)))
        
        self.num_samples = num_samples[:num_layers]
        
        # Build layers
        self.layers = nn.ModuleList()
        
        # First layer
        self.layers.append(
            SAGEConv(
                in_channels=in_channels,
                out_channels=hidden_channels,
                aggr=aggregator,
            )
        )
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.layers.append(
                SAGEConv(
                    in_channels=hidden_channels,
                    out_channels=hidden_channels,
                    aggr=aggregator,
                )
            )
        
        # Output layer
        self.layers.append(
            SAGEConv(
                in_channels=hidden_channels,
                out_channels=out_channels,
                aggr=aggregator,
            )
        )
        
        # Normalization layers
        if use_batch_norm:
            self.norms = nn.ModuleList([
                BatchNorm(hidden_channels) for _ in range(num_layers - 1)
            ])
        else:
            self.norms = None
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Activation
        self.activation = nn.ReLU(inplace=True)
        
        # Residual connections
        self.use_residual = use_residual
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Node features [num_nodes, in_channels]
            edge_index: Edge indices [2, num_edges]
            
        Returns:
            Output logits [num_nodes, out_channels]
        """
        for i, layer in enumerate(self.layers):
            # Store residual
            residual = x if self.use_residual and i > 0 else None
            
            # Forward through layer
            x = layer(x, edge_index)
            
            # Apply normalization (except for last layer)
            if i < len(self.layers) - 1 and self.norms is not None:
                x = self.norms[i](x)
            
            # Apply activation (except for last layer)
            if i < len(self.layers) - 1:
                x = self.activation(x)
                x = self.dropout(x)
            
            # Apply residual connection
            if residual is not None:
                x = x + residual
        
        return F.log_softmax(x, dim=1)
    
    def get_embeddings(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Get node embeddings (before final classification layer).
        
        Args:
            x: Node features [num_nodes, in_channels]
            edge_index: Edge indices [2, num_edges]
            
        Returns:
            Node embeddings [num_nodes, hidden_channels]
        """
        for i, layer in enumerate(self.layers[:-1]):  # Exclude final layer
            x = layer(x, edge_index)
            
            if self.norms is not None:
                x = self.norms[i](x)
            
            x = self.activation(x)
            x = self.dropout(x)
        
        return x
    
    def reset_parameters(self) -> None:
        """Reset model parameters."""
        for layer in self.layers:
            if hasattr(layer, 'reset_parameters'):
                layer.reset_parameters()
        
        if self.norms is not None:
            for norm in self.norms:
                if hasattr(norm, 'reset_parameters'):
                    norm.reset_parameters()
