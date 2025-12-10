"""Training framework for graph neural networks."""

import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from omegaconf import DictConfig
from torch_geometric.data import Data
from tqdm import tqdm

from src.utils.device import get_device
from src.utils.logging import log_epoch, log_training_end, log_training_start


class EarlyStopping:
    """Early stopping utility to prevent overfitting."""
    
    def __init__(self, patience: int = 50, min_delta: float = 0.0, restore_best_weights: bool = True):
        """Initialize early stopping.
        
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as improvement
            restore_best_weights: Whether to restore best weights
        """
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_score = None
        self.counter = 0
        self.best_weights = None
        
    def __call__(self, val_score: float, model: nn.Module) -> bool:
        """Check if training should stop.
        
        Args:
            val_score: Current validation score
            model: Model to potentially save weights
            
        Returns:
            bool: True if training should stop
        """
        if self.best_score is None:
            self.best_score = val_score
            self.save_checkpoint(model)
        elif val_score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                if self.restore_best_weights:
                    model.load_state_dict(self.best_weights)
                return True
        else:
            self.best_score = val_score
            self.counter = 0
            self.save_checkpoint(model)
        
        return False
    
    def save_checkpoint(self, model: nn.Module) -> None:
        """Save model checkpoint."""
        self.best_weights = model.state_dict().copy()


class Trainer:
    """Training framework for graph neural networks."""
    
    def __init__(
        self,
        model: nn.Module,
        data: Data,
        config: DictConfig,
        device: torch.device,
        logger: Any,
    ):
        """Initialize trainer.
        
        Args:
            model: Model to train
            data: Graph data
            config: Configuration object
            device: Device to use for training
            logger: Logger instance
        """
        self.model = model.to(device)
        self.data = data.to(device)
        self.config = config
        self.device = device
        self.logger = logger
        
        # Setup optimizer
        self.optimizer = self._setup_optimizer()
        
        # Setup scheduler
        self.scheduler = self._setup_scheduler()
        
        # Setup early stopping
        self.early_stopping = EarlyStopping(
            patience=config.training.patience,
            restore_best_weights=True,
        )
        
        # Training state
        self.best_val_acc = 0.0
        self.best_epoch = 0
        self.train_losses = []
        self.val_losses = []
        self.train_accs = []
        self.val_accs = []
        
        # Create checkpoint directory
        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    def _setup_optimizer(self) -> optim.Optimizer:
        """Setup optimizer based on configuration."""
        optimizer_name = self.config.training.optimizer.lower()
        
        if optimizer_name == "adam":
            return optim.Adam(
                self.model.parameters(),
                lr=self.config.training.learning_rate,
                weight_decay=self.config.training.weight_decay,
            )
        elif optimizer_name == "sgd":
            return optim.SGD(
                self.model.parameters(),
                lr=self.config.training.learning_rate,
                weight_decay=self.config.training.weight_decay,
                momentum=0.9,
            )
        elif optimizer_name == "adamw":
            return optim.AdamW(
                self.model.parameters(),
                lr=self.config.training.learning_rate,
                weight_decay=self.config.training.weight_decay,
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")
    
    def _setup_scheduler(self) -> Optional[Any]:
        """Setup learning rate scheduler."""
        if self.config.training.scheduler is None:
            return None
        
        scheduler_name = self.config.training.scheduler.lower()
        
        if scheduler_name == "step":
            return optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=50,
                gamma=0.5,
            )
        elif scheduler_name == "cosine":
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.training.epochs,
            )
        elif scheduler_name == "plateau":
            return optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="max",
                factor=0.5,
                patience=20,
            )
        else:
            raise ValueError(f"Unknown scheduler: {scheduler_name}")
    
    def train_epoch(self) -> Tuple[float, float]:
        """Train for one epoch.
        
        Returns:
            Tuple of (loss, accuracy)
        """
        self.model.train()
        self.optimizer.zero_grad()
        
        # Forward pass
        out = self.model(self.data.x, self.data.edge_index)
        loss = F.nll_loss(out[self.data.train_mask], self.data.y[self.data.train_mask])
        
        # Backward pass
        loss.backward()
        self.optimizer.step()
        
        # Calculate accuracy
        pred = out[self.data.train_mask].argmax(dim=1)
        acc = pred.eq(self.data.y[self.data.train_mask]).sum().item() / self.data.train_mask.sum().item()
        
        return loss.item(), acc
    
    def validate(self) -> Tuple[float, float]:
        """Validate the model.
        
        Returns:
            Tuple of (loss, accuracy)
        """
        self.model.eval()
        with torch.no_grad():
            out = self.model(self.data.x, self.data.edge_index)
            loss = F.nll_loss(out[self.data.val_mask], self.data.y[self.data.val_mask])
            
            pred = out[self.data.val_mask].argmax(dim=1)
            acc = pred.eq(self.data.y[self.data.val_mask]).sum().item() / self.data.val_mask.sum().item()
        
        return loss.item(), acc
    
    def test(self) -> float:
        """Test the model.
        
        Returns:
            Test accuracy
        """
        self.model.eval()
        with torch.no_grad():
            out = self.model(self.data.x, self.data.edge_index)
            pred = out[self.data.test_mask].argmax(dim=1)
            acc = pred.eq(self.data.y[self.data.test_mask]).sum().item() / self.data.test_mask.sum().item()
        
        return acc
    
    def save_checkpoint(self, epoch: int, is_best: bool = False) -> None:
        """Save model checkpoint.
        
        Args:
            epoch: Current epoch
            is_best: Whether this is the best model
        """
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_val_acc": self.best_val_acc,
            "best_epoch": self.best_epoch,
            "config": self.config,
        }
        
        if self.scheduler is not None:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()
        
        # Save last checkpoint
        torch.save(checkpoint, self.checkpoint_dir / "last_checkpoint.pt")
        
        # Save best checkpoint
        if is_best:
            torch.save(checkpoint, self.checkpoint_dir / "best_checkpoint.pt")
    
    def load_checkpoint(self, checkpoint_path: str) -> None:
        """Load model checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.best_val_acc = checkpoint["best_val_acc"]
        self.best_epoch = checkpoint["best_epoch"]
        
        if self.scheduler is not None and "scheduler_state_dict" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        
        self.logger.info(f"Loaded checkpoint from {checkpoint_path}")
    
    def train(self) -> Dict[str, Any]:
        """Train the model.
        
        Returns:
            Dictionary containing training results
        """
        log_training_start(self.logger, self.config)
        
        for epoch in tqdm(range(1, self.config.training.epochs + 1), desc="Training"):
            # Train
            train_loss, train_acc = self.train_epoch()
            
            # Validate
            val_loss, val_acc = self.validate()
            
            # Update learning rate
            if self.scheduler is not None:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_acc)
                else:
                    self.scheduler.step()
            
            # Store metrics
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accs.append(train_acc)
            self.val_accs.append(val_acc)
            
            # Update best model
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_epoch = epoch
                self.save_checkpoint(epoch, is_best=True)
            
            # Log progress
            if epoch % self.config.log_interval == 0:
                test_acc = self.test()
                log_epoch(
                    self.logger,
                    epoch,
                    train_loss,
                    val_loss,
                    train_acc,
                    val_acc,
                    test_acc,
                )
            
            # Early stopping
            if self.early_stopping(val_acc, self.model):
                self.logger.info(f"Early stopping at epoch {epoch}")
                break
        
        # Final test
        test_acc = self.test()
        
        # Save final checkpoint
        self.save_checkpoint(epoch, is_best=False)
        
        # Log training end
        log_training_end(self.logger, self.best_epoch, self.best_val_acc)
        
        return {
            "best_epoch": self.best_epoch,
            "best_val_acc": self.best_val_acc,
            "test_acc": test_acc,
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "train_accs": self.train_accs,
            "val_accs": self.val_accs,
        }
