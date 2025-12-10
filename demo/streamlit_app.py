"""Streamlit demo for Graph Convolutional Networks."""

import streamlit as st
import torch
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import networkx as nx
from pathlib import Path
import json

from src.data.datasets import CoraDataset, create_synthetic_dataset
from src.models.gcn import GCN
from src.models.graphsage import GraphSAGE
from src.utils.device import get_device


def load_model_and_data(model_path: str, config_path: str):
    """Load trained model and data."""
    # Load config
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    # Load dataset
    dataset = CoraDataset()
    
    # Create model
    if 'gcn' in model_path.lower():
        model = GCN(
            in_channels=dataset.num_features,
            hidden_channels=config['model']['hidden_channels'],
            out_channels=dataset.num_classes,
            num_layers=config['model']['num_layers'],
            dropout=config['model']['dropout'],
            use_batch_norm=config['model']['use_batch_norm'],
        )
    else:
        model = GraphSAGE(
            in_channels=dataset.num_features,
            hidden_channels=config['model']['hidden_channels'],
            out_channels=dataset.num_classes,
            num_layers=config['model']['num_layers'],
            dropout=config['model']['dropout'],
            use_batch_norm=config['model']['use_batch_norm'],
        )
    
    # Load model weights
    device = get_device('cpu')
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model, dataset, device


def visualize_graph(data, node_colors=None, title="Graph Visualization"):
    """Create interactive graph visualization."""
    # Convert to NetworkX
    G = nx.Graph()
    
    # Add nodes
    for i in range(data.num_nodes):
        G.add_node(i)
    
    # Add edges
    edge_list = data.edge_index.t().numpy()
    G.add_edges_from(edge_list)
    
    # Create layout
    pos = nx.spring_layout(G, k=1, iterations=50)
    
    # Extract coordinates
    x_coords = [pos[node][0] for node in G.nodes()]
    y_coords = [pos[node][1] for node in G.nodes()]
    
    # Create edge traces
    edge_x = []
    edge_y = []
    for edge in G.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
    
    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        line=dict(width=0.5, color='#888'),
        hoverinfo='none',
        mode='lines'
    )
    
    # Create node trace
    node_trace = go.Scatter(
        x=x_coords, y=y_coords,
        mode='markers',
        hoverinfo='text',
        text=[f'Node {i}' for i in G.nodes()],
        marker=dict(
            showscale=True,
            colorscale='Viridis',
            reversescale=True,
            color=node_colors if node_colors is not None else [0] * len(G.nodes()),
            size=10,
            colorbar=dict(
                thickness=15,
                xanchor="left",
                titleside="right"
            ),
            line=dict(width=2, color='black')
        )
    )
    
    # Create figure
    fig = go.Figure(data=[edge_trace, node_trace],
                   layout=go.Layout(
                       title=title,
                       titlefont_size=16,
                       showlegend=False,
                       hovermode='closest',
                       margin=dict(b=20,l=5,r=5,t=40),
                       annotations=[ dict(
                           text="Interactive graph visualization",
                           showarrow=False,
                           xref="paper", yref="paper",
                           x=0.005, y=-0.002,
                           xanchor='left', yanchor='bottom',
                           font=dict(color='#999', size=12)
                       )],
                       xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                       yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)
                   ))
    
    return fig


def main():
    """Main Streamlit app."""
    st.set_page_config(
        page_title="Graph Convolutional Networks Demo",
        page_icon="🕸️",
        layout="wide"
    )
    
    st.title("🕸️ Graph Convolutional Networks Demo")
    st.markdown("Explore Graph Convolutional Networks on the Cora citation dataset")
    
    # Sidebar
    st.sidebar.header("Configuration")
    
    # Model selection
    model_type = st.sidebar.selectbox(
        "Model Type",
        ["GCN", "GraphSAGE"],
        help="Choose the model architecture"
    )
    
    # Dataset selection
    dataset_type = st.sidebar.selectbox(
        "Dataset",
        ["Cora", "Synthetic"],
        help="Choose the dataset to use"
    )
    
    # Load data
    if dataset_type == "Cora":
        dataset = CoraDataset()
        data = dataset.data
    else:
        # Create synthetic dataset
        data = create_synthetic_dataset(
            num_nodes=500,
            num_features=64,
            num_classes=7,
            edge_prob=0.1
        )
        dataset = type('Dataset', (), {
            'num_features': 64,
            'num_classes': 7,
            'data': data
        })()
    
    # Create model
    if model_type == "GCN":
        model = GCN(
            in_channels=dataset.num_features,
            hidden_channels=64,
            out_channels=dataset.num_classes,
            num_layers=2,
            dropout=0.5,
            use_batch_norm=True,
        )
    else:
        model = GraphSAGE(
            in_channels=dataset.num_features,
            hidden_channels=64,
            out_channels=dataset.num_classes,
            num_layers=2,
            dropout=0.5,
            use_batch_norm=True,
        )
    
    # Initialize model (random weights for demo)
    model.eval()
    
    # Main content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("Graph Visualization")
        
        # Get predictions
        with torch.no_grad():
            logits = model(data.x, data.edge_index)
            predictions = logits.argmax(dim=1)
            probabilities = torch.softmax(logits, dim=1)
        
        # Create visualization
        fig = visualize_graph(
            data,
            node_colors=predictions.numpy(),
            title=f"{model_type} Predictions on {dataset_type} Dataset"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.header("Model Information")
        
        # Dataset stats
        st.subheader("Dataset Statistics")
        stats = {
            "Nodes": data.num_nodes,
            "Edges": data.num_edges,
            "Features": data.num_node_features,
            "Classes": len(torch.unique(data.y)),
            "Train Nodes": data.train_mask.sum().item(),
            "Val Nodes": data.val_mask.sum().item(),
            "Test Nodes": data.test_mask.sum().item(),
        }
        
        for key, value in stats.items():
            st.metric(key, value)
        
        # Model performance
        st.subheader("Model Performance")
        
        # Calculate accuracy for each split
        train_acc = (predictions[data.train_mask] == data.y[data.train_mask]).float().mean().item()
        val_acc = (predictions[data.val_mask] == data.y[data.val_mask]).float().mean().item()
        test_acc = (predictions[data.test_mask] == data.y[data.test_mask]).float().mean().item()
        
        st.metric("Train Accuracy", f"{train_acc:.3f}")
        st.metric("Val Accuracy", f"{val_acc:.3f}")
        st.metric("Test Accuracy", f"{test_acc:.3f}")
    
    # Node exploration
    st.header("Node Exploration")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        # Node selector
        node_id = st.selectbox(
            "Select Node",
            range(data.num_nodes),
            help="Choose a node to explore"
        )
        
        # Node information
        st.subheader(f"Node {node_id} Information")
        
        # Get node features (first 10 for display)
        features = data.x[node_id][:10].numpy()
        feature_df = pd.DataFrame({
            'Feature': [f'Feature {i}' for i in range(len(features))],
            'Value': features
        })
        st.dataframe(feature_df, use_container_width=True)
    
    with col2:
        # Node predictions
        st.subheader("Predictions")
        
        # True label
        true_label = data.y[node_id].item()
        st.metric("True Label", f"Class {true_label}")
        
        # Predicted label
        pred_label = predictions[node_id].item()
        confidence = probabilities[node_id][pred_label].item()
        st.metric("Predicted Label", f"Class {pred_label}")
        st.metric("Confidence", f"{confidence:.3f}")
        
        # Class probabilities
        prob_df = pd.DataFrame({
            'Class': [f'Class {i}' for i in range(dataset.num_classes)],
            'Probability': probabilities[node_id].numpy()
        })
        
        fig_prob = px.bar(
            prob_df,
            x='Class',
            y='Probability',
            title=f"Class Probabilities for Node {node_id}",
            color='Probability',
            color_continuous_scale='viridis'
        )
        st.plotly_chart(fig_prob, use_container_width=True)
    
    # Neighbor analysis
    st.header("Neighbor Analysis")
    
    # Get neighbors
    edge_index = data.edge_index
    neighbors = []
    for i in range(edge_index.shape[1]):
        if edge_index[0, i] == node_id:
            neighbors.append(edge_index[1, i].item())
        elif edge_index[1, i] == node_id:
            neighbors.append(edge_index[0, i].item())
    
    st.subheader(f"Neighbors of Node {node_id}")
    st.write(f"Number of neighbors: {len(neighbors)}")
    
    if neighbors:
        # Neighbor predictions
        neighbor_preds = predictions[neighbors].numpy()
        neighbor_df = pd.DataFrame({
            'Neighbor': neighbors,
            'Predicted Class': neighbor_preds,
            'True Class': data.y[neighbors].numpy()
        })
        st.dataframe(neighbor_df, use_container_width=True)
        
        # Neighbor class distribution
        neighbor_class_counts = pd.Series(neighbor_preds).value_counts().sort_index()
        fig_neighbors = px.bar(
            x=[f'Class {i}' for i in neighbor_class_counts.index],
            y=neighbor_class_counts.values,
            title=f"Neighbor Class Distribution for Node {node_id}",
            color=neighbor_class_counts.values,
            color_continuous_scale='viridis'
        )
        st.plotly_chart(fig_neighbors, use_container_width=True)
    
    # Model comparison
    st.header("Model Comparison")
    
    # Create both models for comparison
    gcn_model = GCN(
        in_channels=dataset.num_features,
        hidden_channels=64,
        out_channels=dataset.num_classes,
        num_layers=2,
        dropout=0.5,
        use_batch_norm=True,
    )
    
    sage_model = GraphSAGE(
        in_channels=dataset.num_features,
        hidden_channels=64,
        out_channels=dataset.num_classes,
        num_layers=2,
        dropout=0.5,
        use_batch_norm=True,
    )
    
    # Get predictions from both models
    gcn_model.eval()
    sage_model.eval()
    
    with torch.no_grad():
        gcn_logits = gcn_model(data.x, data.edge_index)
        gcn_preds = gcn_logits.argmax(dim=1)
        gcn_test_acc = (gcn_preds[data.test_mask] == data.y[data.test_mask]).float().mean().item()
        
        sage_logits = sage_model(data.x, data.edge_index)
        sage_preds = sage_logits.argmax(dim=1)
        sage_test_acc = (sage_preds[data.test_mask] == data.y[data.test_mask]).float().mean().item()
    
    # Comparison metrics
    comparison_df = pd.DataFrame({
        'Model': ['GCN', 'GraphSAGE'],
        'Test Accuracy': [gcn_test_acc, sage_test_acc],
        'Parameters': [sum(p.numel() for p in gcn_model.parameters()), 
                      sum(p.numel() for p in sage_model.parameters())]
    })
    
    st.dataframe(comparison_df, use_container_width=True)
    
    # Accuracy comparison chart
    fig_comparison = px.bar(
        comparison_df,
        x='Model',
        y='Test Accuracy',
        title="Model Performance Comparison",
        color='Test Accuracy',
        color_continuous_scale='viridis'
    )
    st.plotly_chart(fig_comparison, use_container_width=True)


if __name__ == "__main__":
    main()
