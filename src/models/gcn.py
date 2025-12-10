"""Graph Convolutional Network implementation with modern enhancements."""

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.nn.norm import BatchNorm, LayerNorm


class GCNLayer(nn.Module):
    """Enhanced GCN layer with optional normalization and residual connections."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout: float = 0.0,
        use_batch_norm: bool = False,
        use_layer_norm: bool = False,
        use_residual: bool = False,
        add_self_loops: bool = True,
        normalize: bool = True,
        bias: bool = True,
    ):
        """Initialize GCN layer.
        
        Args:
            in_channels: Input feature dimension
            out_channels: Output feature dimension
            dropout: Dropout rate
            use_batch_norm: Whether to use batch normalization
            use_layer_norm: Whether to use layer normalization
            use_residual: Whether to use residual connections
            add_self_loops: Whether to add self-loops
            normalize: Whether to normalize adjacency matrix
            bias: Whether to use bias
        """
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.use_residual = use_residual and (in_channels == out_channels)
        
        # GCN convolution
        self.conv = GCNConv(
            in_channels=in_channels,
            out_channels=out_channels,
            add_self_loops=add_self_loops,
            normalize=normalize,
            bias=bias,
        )
        
        # Normalization
        self.batch_norm = BatchNorm(out_channels) if use_batch_norm else None
        self.layer_norm = LayerNorm(out_channels) if use_layer_norm else None
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Activation
        self.activation = nn.ReLU(inplace=True)
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Node features [num_nodes, in_channels]
            edge_index: Edge indices [2, num_edges]
            
        Returns:
            Output features [num_nodes, out_channels]
        """
        # Store residual
        residual = x if self.use_residual else None
        
        # Convolution
        x = self.conv(x, edge_index)
        
        # Normalization
        if self.batch_norm is not None:
            x = self.batch_norm(x)
        elif self.layer_norm is not None:
            x = self.layer_norm(x)
        
        # Activation
        x = self.activation(x)
        
        # Dropout
        x = self.dropout(x)
        
        # Residual connection
        if residual is not None:
            x = x + residual
        
        return x


class GCN(nn.Module):
    """Graph Convolutional Network with modern enhancements.
    
    This implementation includes:
    - Multiple GCN layers with configurable depth
    - Optional batch/layer normalization
    - Residual connections
    - Dropout for regularization
    - Flexible architecture configuration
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
        use_layer_norm: bool = False,
        add_self_loops: bool = True,
        normalize: bool = True,
        bias: bool = True,
    ):
        """Initialize GCN model.
        
        Args:
            in_channels: Input feature dimension
            hidden_channels: Hidden feature dimension
            out_channels: Output feature dimension
            num_layers: Number of GCN layers
            dropout: Dropout rate
            use_batch_norm: Whether to use batch normalization
            use_residual: Whether to use residual connections
            use_layer_norm: Whether to use layer normalization
            add_self_loops: Whether to add self-loops
            normalize: Whether to normalize adjacency matrix
            bias: Whether to use bias
        """
        super().__init__()
        
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        
        # Build layers
        self.layers = nn.ModuleList()
        
        # Input layer
        if num_layers == 1:
            self.layers.append(
                GCNLayer(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    dropout=0.0,  # No dropout on final layer
                    use_batch_norm=False,  # No normalization on final layer
                    use_layer_norm=False,
                    use_residual=False,
                    add_self_loops=add_self_loops,
                    normalize=normalize,
                    bias=bias,
                )
            )
        else:
            # First layer
            self.layers.append(
                GCNLayer(
                    in_channels=in_channels,
                    out_channels=hidden_channels,
                    dropout=dropout,
                    use_batch_norm=use_batch_norm,
                    use_layer_norm=use_layer_norm,
                    use_residual=False,  # No residual on first layer
                    add_self_loops=add_self_loops,
                    normalize=normalize,
                    bias=bias,
                )
            )
            
            # Hidden layers
            for _ in range(num_layers - 2):
                self.layers.append(
                    GCNLayer(
                        in_channels=hidden_channels,
                        out_channels=hidden_channels,
                        dropout=dropout,
                        use_batch_norm=use_batch_norm,
                        use_layer_norm=use_layer_norm,
                        use_residual=use_residual,
                        add_self_loops=add_self_loops,
                        normalize=normalize,
                        bias=bias,
                    )
                )
            
            # Output layer
            self.layers.append(
                GCNLayer(
                    in_channels=hidden_channels,
                    out_channels=out_channels,
                    dropout=0.0,  # No dropout on final layer
                    use_batch_norm=False,  # No normalization on final layer
                    use_layer_norm=False,
                    use_residual=False,
                    add_self_loops=add_self_loops,
                    normalize=normalize,
                    bias=bias,
                )
            )
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Node features [num_nodes, in_channels]
            edge_index: Edge indices [2, num_edges]
            
        Returns:
            Output logits [num_nodes, out_channels]
        """
        for layer in self.layers:
            x = layer(x, edge_index)
        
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
        
        return x
    
    def reset_parameters(self) -> None:
        """Reset model parameters."""
        for layer in self.layers:
            if hasattr(layer, 'reset_parameters'):
                layer.reset_parameters()
