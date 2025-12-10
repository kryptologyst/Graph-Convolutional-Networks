"""Logging utilities for the project."""

import logging
import os
from pathlib import Path
from typing import Optional

import torch
from omegaconf import DictConfig


def setup_logging(config: DictConfig) -> logging.Logger:
    """Setup logging configuration.
    
    Args:
        config: Configuration object
        
    Returns:
        logging.Logger: Configured logger
    """
    # Create logs directory
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    
    # Setup logging
    logging.basicConfig(
        level=getattr(logging, config.log_level),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_dir / "training.log"),
            logging.StreamHandler(),
        ],
    )
    
    logger = logging.getLogger(__name__)
    logger.info(f"Logging setup complete. Level: {config.log_level}")
    
    return logger


def log_model_info(logger: logging.Logger, model: torch.nn.Module, config: DictConfig) -> None:
    """Log model information.
    
    Args:
        logger: Logger instance
        model: PyTorch model
        config: Configuration object
    """
    from src.utils.device import count_parameters, get_model_size
    
    logger.info("=" * 50)
    logger.info("MODEL INFORMATION")
    logger.info("=" * 50)
    logger.info(f"Model: {model.__class__.__name__}")
    logger.info(f"Parameters: {count_parameters(model):,}")
    logger.info(f"Size: {get_model_size(model)}")
    logger.info(f"Device: {next(model.parameters()).device}")
    logger.info("=" * 50)


def log_training_start(logger: logging.Logger, config: DictConfig) -> None:
    """Log training start information.
    
    Args:
        logger: Logger instance
        config: Configuration object
    """
    logger.info("=" * 50)
    logger.info("TRAINING STARTED")
    logger.info("=" * 50)
    logger.info(f"Seed: {config.seed}")
    logger.info(f"Device: {config.device}")
    logger.info(f"Epochs: {config.training.epochs}")
    logger.info(f"Learning Rate: {config.training.learning_rate}")
    logger.info(f"Weight Decay: {config.training.weight_decay}")
    logger.info("=" * 50)


def log_epoch(
    logger: logging.Logger,
    epoch: int,
    train_loss: float,
    val_loss: float,
    train_acc: float,
    val_acc: float,
    test_acc: Optional[float] = None,
) -> None:
    """Log epoch information.
    
    Args:
        logger: Logger instance
        epoch: Current epoch
        train_loss: Training loss
        val_loss: Validation loss
        train_acc: Training accuracy
        val_acc: Validation accuracy
        test_acc: Test accuracy (optional)
    """
    if test_acc is not None:
        logger.info(
            f"Epoch {epoch:03d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Val Acc: {val_acc:.4f} | "
            f"Test Acc: {test_acc:.4f}"
        )
    else:
        logger.info(
            f"Epoch {epoch:03d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )


def log_training_end(logger: logging.Logger, best_epoch: int, best_val_acc: float) -> None:
    """Log training end information.
    
    Args:
        logger: Logger instance
        best_epoch: Best epoch number
        best_val_acc: Best validation accuracy
    """
    logger.info("=" * 50)
    logger.info("TRAINING COMPLETED")
    logger.info("=" * 50)
    logger.info(f"Best Epoch: {best_epoch}")
    logger.info(f"Best Val Acc: {best_val_acc:.4f}")
    logger.info("=" * 50)
