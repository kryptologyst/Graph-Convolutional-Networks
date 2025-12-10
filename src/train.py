"""Main training script for Graph Convolutional Networks."""

import argparse
from pathlib import Path
from typing import Any, Dict

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from src.data.datasets import load_dataset
from src.eval.evaluator import NodeClassificationEvaluator
from src.models.gcn import GCN
from src.models.graphsage import GraphSAGE
from src.train.trainer import Trainer
from src.utils.device import setup_environment
from src.utils.logging import log_model_info, setup_logging


def create_model(config: DictConfig, dataset) -> torch.nn.Module:
    """Create model based on configuration.
    
    Args:
        config: Configuration object
        dataset: Dataset object
        
    Returns:
        Model instance
    """
    model_config = config.model
    
    if model_config._target_ == "src.models.gcn.GCN":
        return GCN(
            in_channels=dataset.num_features,
            hidden_channels=model_config.hidden_channels,
            out_channels=dataset.num_classes,
            num_layers=model_config.num_layers,
            dropout=model_config.dropout,
            use_batch_norm=model_config.use_batch_norm,
            use_residual=model_config.use_residual,
            use_layer_norm=model_config.use_layer_norm,
            add_self_loops=model_config.add_self_loops,
            normalize=model_config.normalize,
            bias=model_config.bias,
        )
    elif model_config._target_ == "src.models.graphsage.GraphSAGE":
        return GraphSAGE(
            in_channels=dataset.num_features,
            hidden_channels=model_config.hidden_channels,
            out_channels=dataset.num_classes,
            num_layers=model_config.num_layers,
            dropout=model_config.dropout,
            use_batch_norm=model_config.use_batch_norm,
            use_residual=model_config.use_residual,
            aggregator=model_config.aggregator,
            num_samples=model_config.num_samples,
        )
    else:
        raise ValueError(f"Unknown model: {model_config._target_}")


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(config: DictConfig) -> None:
    """Main training function.
    
    Args:
        config: Configuration object
    """
    # Setup environment
    device = setup_environment(config)
    logger = setup_logging(config)
    
    logger.info("Starting Graph Convolutional Networks training")
    logger.info(f"Configuration:\n{OmegaConf.to_yaml(config)}")
    
    # Load dataset
    logger.info("Loading dataset...")
    dataset = load_dataset(config)
    logger.info(f"Dataset stats: {dataset.get_stats()}")
    
    # Create model
    logger.info("Creating model...")
    model = create_model(config, dataset)
    log_model_info(logger, model, config)
    
    # Create trainer
    logger.info("Setting up trainer...")
    trainer = Trainer(model, dataset.data, config, device, logger)
    
    # Train model
    logger.info("Starting training...")
    training_results = trainer.train()
    
    # Evaluate model
    logger.info("Evaluating model...")
    evaluator = NodeClassificationEvaluator(config, device)
    evaluation_results = evaluator.evaluate(
        model,
        dataset.data,
        save_predictions=config.evaluation.save_predictions,
        save_embeddings=config.evaluation.compute_embeddings,
    )
    
    # Log final results
    logger.info("=" * 50)
    logger.info("FINAL RESULTS")
    logger.info("=" * 50)
    logger.info(f"Best Validation Accuracy: {training_results['best_val_acc']:.4f}")
    logger.info(f"Test Accuracy: {training_results['test_acc']:.4f}")
    
    if 'test_metrics' in evaluation_results:
        logger.info("Test Metrics:")
        for metric, value in evaluation_results['test_metrics'].items():
            logger.info(f"  {metric}: {value:.4f}")
    
    logger.info("=" * 50)
    logger.info("Training completed successfully!")


if __name__ == "__main__":
    main()
