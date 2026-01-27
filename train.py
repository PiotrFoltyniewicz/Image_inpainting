import torch
import torch.optim as optim
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch.amp import autocast, GradScaler
import os
import time
from tqdm import tqdm
import numpy as np
from pathlib import Path
import json
import argparse

from model import ARACInpaintModel
from losses import CompositeLoss
from dataset import create_dataloaders
from utils import save_checkpoint, load_checkpoint, visualize_results
from adaptive_hyperparams import AdaptiveHyperparameterManager
from custom_optimizers import create_optimizer
import matplotlib.pyplot as plt
import matplotlib
from torch.utils.tensorboard import SummaryWriter
matplotlib.use('Agg')



class Trainer:
    def __init__(self, config, rank=0, world_size=1):
        self.config = config
        self.rank = rank
        self.world_size = world_size
        self.is_distributed = world_size > 1
        self.device = torch.device(f'cuda:{rank}' if torch.cuda.is_available() else 'cpu')
        
        if self.rank == 0:
            print(f"Using device: {self.device}")
            if self.is_distributed:
                print(f"Distributed training on {world_size} GPUs")
        
        # Create model
        self.model = ARACInpaintModel().to(self.device)
        
        # Wrap model with DDP if distributed
        if self.is_distributed:
            self.model = DDP(self.model, device_ids=[rank], output_device=rank,
                           find_unused_parameters=True)
            # Access the actual model for saving/loading
            self.model_module = self.model.module
        else:
            self.model_module = self.model
        
        # Create loss
        self.criterion = CompositeLoss(config)
        
        # Optimizers
        model_params = self.model_module if self.is_distributed else self.model
        
        # Get optimizer settings from config
        optimizer_type = config.get('optimizer_type', 'lookahead_adamgc')
        optimizer_g_type = config.get('optimizer_g_type', optimizer_type)
        optimizer_d_type = config.get('optimizer_d_type', optimizer_type)
        optimizer_f_type = config.get('optimizer_f_type', optimizer_type)
        
        # Create custom optimizers
        self.optimizer_g = create_optimizer(
            model_params.generator.parameters(),
            lr=config['lr_g'],
            betas=(0.5, 0.999),
            weight_decay=config.get('weight_decay_g', 1e-5),
            use_gc=config.get('use_gradient_centralization', True),
            lookahead_k=config.get('lookahead_k', 5),
            lookahead_alpha=config.get('lookahead_alpha', 0.5)
        )
        
        self.optimizer_d = create_optimizer(
            model_params.discriminator.parameters(),
            lr=config['lr_d'],
            betas=(0.5, 0.999),
            weight_decay=config.get('weight_decay_d', 1e-5),
            use_gc=config.get('use_gradient_centralization', True),
            lookahead_k=config.get('lookahead_k', 5),
            lookahead_alpha=config.get('lookahead_alpha', 0.5)
        )
        
        self.optimizer_f = create_optimizer(
            model_params.feature_extractor.parameters(),
            lr=config['lr_f'],
            betas=(0.5, 0.999),
            weight_decay=config.get('weight_decay_f', 1e-5),
            use_gc=config.get('use_gradient_centralization', True),
            lookahead_k=config.get('lookahead_k', 5),
            lookahead_alpha=config.get('lookahead_alpha', 0.5)
        )
        
        # Learning rate schedulers
        self.scheduler_g = optim.lr_scheduler.StepLR(
            self.optimizer_g, 
            step_size=config['lr_decay_step'], 
            gamma=config['lr_decay_gamma']
        )
        
        self.scheduler_d = optim.lr_scheduler.StepLR(
            self.optimizer_d, 
            step_size=config['lr_decay_step'], 
            gamma=config['lr_decay_gamma']
        )
        
        self.scheduler_f = optim.lr_scheduler.StepLR(
            self.optimizer_f, 
            step_size=config['lr_decay_step'], 
            gamma=config['lr_decay_gamma']
        )
        
        # Mixed precision training
        self.scaler_g = GradScaler(device='cuda')
        self.scaler_d = GradScaler(device='cuda')
        self.scaler_f = GradScaler(device='cuda')
        
        # Create directories
        self.checkpoint_dir = Path(config['checkpoint_dir'])
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.sample_dir = Path(config['sample_dir'])
        self.sample_dir.mkdir(parents=True, exist_ok=True)
        
        # TensorBoard
        self.use_tensorboard = config.get('use_tensorboard', True)
        if self.use_tensorboard and rank == 0:
            self.tb_writer = SummaryWriter(log_dir=str(self.checkpoint_dir / 'tensorboard'))
            print(f" TensorBoard logging enabled: {self.checkpoint_dir / 'tensorboard'}")
        else:
            self.tb_writer = None
        
        # Training state
        self.start_epoch = 0
        self.global_step = 0
        self.best_loss = float('inf')
        
        # Training history for plotting
        self.history = {
            'train_losses': {'g_total': [], 'g_l1': [], 'g_perceptual': [], 'g_style': [],
                           'g_adversarial': [], 'g_contrastive': [], 'g_tv': [],
                           'd_total': [], 'd_real': [], 'd_fake': []},
            'val_losses': {'g_total': [], 'g_l1': [], 'g_perceptual': [], 'g_style': [],
                         'g_adversarial': [], 'g_contrastive': [], 'g_tv': [],
                         'd_total': [], 'd_real': [], 'd_fake': []},
            'val_metrics': {'psnr_full': [], 'mae_full': [], 'psnr_masked': [], 'mae_masked': []},
            'epoch_times': [],
            'learning_rates': {'g': [], 'd': [], 'f': []}
        }
        self.training_start_time = None
        self.total_training_time = 0
        
        # Adaptive hyperparameter manager
        if config.get('use_adaptive_hyperparams', False):
            optimizers = {
                'optimizer_g': self.optimizer_g,
                'optimizer_d': self.optimizer_d,
                'optimizer_f': self.optimizer_f
            }
            self.adaptive_manager = AdaptiveHyperparameterManager(
                config, optimizers, config['num_epochs']
            )
            if self.rank == 0:
                print("\n Adaptive hyperparameters enabled")
                if config.get('adaptive_loss_mode', 'magnitude') != 'none':
                    print(f"  - Loss weight adaptation: {config.get('adaptive_loss_mode')}")
                if config.get('use_cosine_annealing', False):
                    print(f"  - Cosine annealing LR with {config.get('warmup_epochs', 5)} warmup epochs")
                if config.get('use_temperature_annealing', False):
                    print(f"  - Temperature annealing: {config.get('temperature', 0.07)} → {config.get('final_temperature', 0.03)}")
                if config.get('use_curriculum_masks', False):
                    print(f"  - Curriculum masks: {config.get('initial_mask_coverage', 0.1):.1%} → {config.get('final_mask_coverage', 0.4):.1%} coverage")
        else:
            self.adaptive_manager = None
        
        # Load checkpoint if resume
        if config.get('resume', False) and config.get('checkpoint_path'):
            self.load_checkpoint(config['checkpoint_path'])
    
    def load_checkpoint(self, checkpoint_path):
        if self.rank == 0:
            print(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = load_checkpoint(checkpoint_path, self.model_module, 
                                     self.optimizer_g, self.optimizer_d, self.optimizer_f)
        
        if checkpoint:
            self.start_epoch = checkpoint['epoch']
            self.global_step = checkpoint['global_step']
            self.best_loss = checkpoint.get('best_loss', float('inf'))
            if self.rank == 0:
                print(f"Resumed from epoch {self.start_epoch}")
    
    def train_step(self, batch):
        ground_truth = batch['image'].to(self.device)
        masked_image = batch['masked_image'].to(self.device)
        mask = batch['mask'].to(self.device)
        
        batch_size = ground_truth.size(0)
        
        # ==================== Train Discriminator ====================
        self.optimizer_d.zero_grad()
        
        with autocast(device_type='cuda'):
            # Generate fake images
            with torch.no_grad():
                output, generated = self.model(masked_image, mask)
            
            # Discriminator predictions
            real_preds = self.model.discriminator(ground_truth)
            fake_preds = self.model.discriminator(output.detach())
            
            # Discriminator loss
            d_losses = self.criterion.compute_discriminator_loss(real_preds, fake_preds)
            d_loss = d_losses['total']
        
        self.scaler_d.scale(d_loss).backward()
        self.scaler_d.step(self.optimizer_d)
        self.scaler_d.update()
        
        # ==================== Train Generator ====================
        self.optimizer_g.zero_grad()
        self.optimizer_f.zero_grad()
        
        with autocast(device_type='cuda'):
            # Generate images
            output, generated = self.model(masked_image, mask)
            
            # Discriminator predictions for generator
            fake_preds = self.model.discriminator(output)
            
            # Extract features for contrastive loss
            _, emb_gen = self.model.feature_extractor(output)
            _, emb_gt = self.model.feature_extractor(ground_truth)
            
            # Generator loss
            g_losses = self.criterion.compute_generator_loss(
                output, ground_truth, mask,
                fake_preds, emb_gen, emb_gt
            )
            g_loss = g_losses['total']
        
        self.scaler_g.scale(g_loss).backward()
        self.scaler_g.step(self.optimizer_g)
        self.scaler_g.step(self.optimizer_f)
        self.scaler_g.update()
        
        # Combine losses for logging
        losses = {
            'g_total': g_losses['total'].item(),
            'g_l1': g_losses['l1'].item(),
            'g_perceptual': g_losses['perceptual'].item(),
            'g_style': g_losses['style'].item(),
            'g_adversarial': g_losses['adversarial'].item(),
            'g_contrastive': g_losses['contrastive'].item(),
            'g_tv': g_losses['tv'].item(),
            'd_total': d_losses['total'].item(),
            'd_real': d_losses['real'].item(),
            'd_fake': d_losses['fake'].item(),
        }
        
        return losses, output
    
    def compute_gradient_norm(self, model):
        total_norm = 0.0
        for p in model.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** 0.5
        return total_norm
    
    def train_epoch(self, train_loader, epoch):
        self.model.train()
        
        # Update adaptive hyperparameters at the start of each epoch
        if self.adaptive_manager is not None:
            # Get losses from last batch (or None for first epoch)
            last_losses = getattr(self, '_last_epoch_losses', None)
            adaptive_params = self.adaptive_manager.step(epoch, last_losses)
            
            # Update config with adaptive values
            if 'loss_weights' in adaptive_params:
                self.config.update(adaptive_params['loss_weights'])
                # Update criterion with new weights
                self.criterion.update_weights(self.config)
            
            if 'temperature' in adaptive_params:
                self.config['temperature'] = adaptive_params['temperature']
                self.criterion.update_weights(self.config)
            
            # Log adaptive changes
            if self.rank == 0 and epoch % 5 == 0:
                print(f"\n[Epoch {epoch}] Adaptive Hyperparameters:")
                if 'loss_weights' in adaptive_params:
                    weights = adaptive_params['loss_weights']
                    print(f"  Loss Weights: L1={weights['lambda_l1']:.3f}, Perc={weights['lambda_perceptual']:.3f}, "
                          f"Adv={weights['lambda_adversarial']:.4f}, Style={weights['lambda_style']:.1f}")
                if 'lr_g' in adaptive_params:
                    print(f"  Learning Rates: G={adaptive_params['lr_g']:.6f}, D={adaptive_params['lr_d']:.6f}, F={adaptive_params['lr_f']:.6f}")
                if 'temperature' in adaptive_params:
                    print(f"  Temperature: {adaptive_params['temperature']:.4f}")
                if 'mask_coverage' in adaptive_params:
                    print(f"  Mask Coverage: {adaptive_params['mask_coverage']:.2%}")
        
        epoch_losses = {
            'g_total': [], 'g_l1': [], 'g_perceptual': [], 'g_style': [],
            'g_adversarial': [], 'g_contrastive': [], 'g_tv': [],
            'd_total': [], 'd_real': [], 'd_fake': []
        }
        
        # Training dynamics metrics (non-loss)
        epoch_dynamics = {
            'g_grad_norm': [],
            'd_grad_norm': [],
            'learning_rate_g': [],
            'learning_rate_d': [],
        }
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{self.config['num_epochs']}")
        
        for batch_idx, batch in enumerate(pbar):
            losses, output = self.train_step(batch)
            
            # Accumulate losses
            for key, value in losses.items():
                epoch_losses[key].append(value)
            
            # Collect training dynamics metrics
            g_grad_norm = self.compute_gradient_norm(self.model.generator)
            d_grad_norm = self.compute_gradient_norm(self.model.discriminator)
            
            epoch_dynamics['g_grad_norm'].append(g_grad_norm)
            epoch_dynamics['d_grad_norm'].append(d_grad_norm)
            epoch_dynamics['learning_rate_g'].append(self.optimizer_g.param_groups[0]['lr'])
            epoch_dynamics['learning_rate_d'].append(self.optimizer_d.param_groups[0]['lr'])
            
            # Update progress bar
            pbar.set_postfix({
                'G_loss': f"{losses['g_total']:.4f}",
                'D_loss': f"{losses['d_total']:.4f}",
                'L1': f"{losses['g_l1']:.4f}",
                'G_grad': f"{g_grad_norm:.2f}"
            })
            
            self.global_step += 1
            
            # Log to TensorBoard
            if self.tb_writer and batch_idx % 10 == 0:
                for key, value in losses.items():
                    self.tb_writer.add_scalar(f'Train/{key}', value, self.global_step)
                self.tb_writer.add_scalar('Train/g_grad_norm', g_grad_norm, self.global_step)
                self.tb_writer.add_scalar('Train/d_grad_norm', d_grad_norm, self.global_step)
                self.tb_writer.add_scalar('Train/lr_g', self.optimizer_g.param_groups[0]['lr'], self.global_step)
                self.tb_writer.add_scalar('Train/lr_d', self.optimizer_d.param_groups[0]['lr'], self.global_step)
            
            # Save samples periodically
            if batch_idx % self.config['sample_interval'] == 0:
                self.save_samples(batch, output, epoch, batch_idx)
        
        # Average losses and dynamics
        avg_losses = {key: np.mean(values) for key, values in epoch_losses.items()}
        avg_dynamics = {key: np.mean(values) for key, values in epoch_dynamics.items()}
        
        # Store for next epoch's adaptive update
        if self.adaptive_manager is not None:
            self._last_epoch_losses = {
                'l1': avg_losses['g_l1'],
                'perceptual': avg_losses['g_perceptual'],
                'style': avg_losses['g_style'],
                'adversarial': avg_losses['g_adversarial'],
                'contrastive': avg_losses['g_contrastive'],
                'tv': avg_losses['g_tv']
            }
        
        return avg_losses, avg_dynamics
    
    @torch.no_grad()
    def validate(self, val_loader, epoch):
        self.model.eval()
        val_losses = {
            'g_total': [], 'g_l1': [], 'g_perceptual': [], 'g_style': [],
            'g_adversarial': [], 'g_contrastive': [], 'g_tv': [],
            'd_total': [], 'd_real': [], 'd_fake': []
        }
        
        # Performance metrics (non-loss)
        val_metrics = {
            'psnr_full': [],
            'mae_full': [],
            'psnr_masked': [],
            'mae_masked': []
        }
        
        for batch in tqdm(val_loader, desc="Validation"):
            ground_truth = batch['image'].to(self.device)
            masked_image = batch['masked_image'].to(self.device)
            mask = batch['mask'].to(self.device)
            
            # Generate images
            output, generated = self.model(masked_image, mask)
            
            # Compute losses
            fake_preds = self.model.discriminator(output)
            real_preds = self.model.discriminator(ground_truth)
            
            _, emb_gen = self.model.feature_extractor(output)
            _, emb_gt = self.model.feature_extractor(ground_truth)
            
            g_losses = self.criterion.compute_generator_loss(
                output, ground_truth, mask,
                fake_preds, emb_gen, emb_gt
            )
            
            d_losses = self.criterion.compute_discriminator_loss(real_preds, fake_preds)
            
            # Accumulate losses
            val_losses['g_total'].append(g_losses['total'].item())
            val_losses['g_l1'].append(g_losses['l1'].item())
            val_losses['g_perceptual'].append(g_losses['perceptual'].item())
            val_losses['g_style'].append(g_losses['style'].item())
            val_losses['g_adversarial'].append(g_losses['adversarial'].item())
            val_losses['g_contrastive'].append(g_losses['contrastive'].item())
            val_losses['g_tv'].append(g_losses['tv'].item())
            val_losses['d_total'].append(d_losses['total'].item())
            val_losses['d_real'].append(d_losses['real'].item())
            val_losses['d_fake'].append(d_losses['fake'].item())
            
            # Compute performance metrics
            from utils import compute_metrics
            metrics = compute_metrics(output, ground_truth, mask)
            val_metrics['psnr_full'].append(metrics['psnr_full'])
            val_metrics['mae_full'].append(metrics['mae_full'])
            val_metrics['psnr_masked'].append(metrics['psnr_masked'])
            val_metrics['mae_masked'].append(metrics['mae_masked'])
        
        avg_losses = {key: np.mean(values) for key, values in val_losses.items()}
        avg_metrics = {key: np.mean(values) for key, values in val_metrics.items()}
        
        # Log validation to TensorBoard
        if self.tb_writer:
            for key, value in avg_losses.items():
                self.tb_writer.add_scalar(f'Val/{key}', value, self.global_step)
            for key, value in avg_metrics.items():
                self.tb_writer.add_scalar(f'Val/{key}', value, self.global_step)
        
        return avg_losses, avg_metrics
    
    def save_samples(self, batch, output, epoch, batch_idx):
        visualize_results(
            batch['image'][:4],
            batch['masked_image'][:4],
            output[:4],
            batch['mask'][:4],
            save_path=self.sample_dir / f"epoch_{epoch}_batch_{batch_idx}.png"
        )
        
        # Log images to TensorBoard
        if self.tb_writer and batch_idx % self.config['sample_interval'] == 0:
            import torchvision
            # Move all tensors to CPU and create grid
            img_grid = torchvision.utils.make_grid(
                torch.cat([
                    batch['image'][:4].cpu(), 
                    batch['masked_image'][:4].cpu(), 
                    output[:4].cpu()
                ], dim=0), 
                nrow=4, normalize=True, value_range=(-1, 1)
            )
            self.tb_writer.add_image(f'Samples/epoch_{epoch}', img_grid, self.global_step)
    
    def train(self, train_loader, val_loader=None):
        if self.rank == 0:
            print(f"\nStarting training from epoch {self.start_epoch}")
            print(f"Total epochs: {self.config['num_epochs']}")
            print(f"Batch size: {self.config['batch_size']}")
            print(f"Training samples: {len(train_loader.dataset)}")
            self.training_start_time = time.time()
        
        for epoch in range(self.start_epoch, self.config['num_epochs']):
            # Set epoch for distributed sampler
            if self.is_distributed and hasattr(train_loader.sampler, 'set_epoch'):
                train_loader.sampler.set_epoch(epoch)
            
            epoch_start_time = time.time()
            
            # Train
            train_losses, train_dynamics = self.train_epoch(train_loader, epoch)
            
            # Validate (only on rank 0 or when not distributed)
            val_metrics = None
            if val_loader is not None and self.rank == 0:
                val_losses, val_metrics = self.validate(val_loader, epoch)
                print(f"\nValidation:")
                print(f"  Losses - G: {val_losses['g_total']:.4f}, D: {val_losses['d_total']:.4f}")
                print(f"  Metrics - PSNR: {val_metrics['psnr_masked']:.2f} dB, MAE: {val_metrics['mae_masked']:.4f}")
                current_loss = val_losses['g_total']
            else:
                current_loss = train_losses['g_total']
            
            # Print epoch summary (only on rank 0)
            if self.rank == 0:
                epoch_time = time.time() - epoch_start_time
                print(f"\nEpoch {epoch} Summary:")
                print(f"Time: {epoch_time:.2f}s")
                print(f"Train Losses:")
                print(f"  G_loss: {train_losses['g_total']:.4f}, D_loss: {train_losses['d_total']:.4f}")
                print(f"  L1: {train_losses['g_l1']:.4f}, Perceptual: {train_losses['g_perceptual']:.4f}")
                print(f"Train Dynamics:")
                print(f"  G_grad_norm: {train_dynamics['g_grad_norm']:.4f}, D_grad_norm: {train_dynamics['d_grad_norm']:.4f}")
                print(f"  LR_G: {train_dynamics['learning_rate_g']:.6f}, LR_D: {train_dynamics['learning_rate_d']:.6f}")
                
                # Store history for plotting
                for key in self.history['train_losses']:
                    self.history['train_losses'][key].append(train_losses[key])
                
                if val_loader is not None:
                    for key in self.history['val_losses']:
                        self.history['val_losses'][key].append(val_losses[key])
                    for key in self.history['val_metrics']:
                        self.history['val_metrics'][key].append(val_metrics[key])
                
                self.history['epoch_times'].append(epoch_time)
                self.history['learning_rates']['g'].append(train_dynamics['learning_rate_g'])
                self.history['learning_rates']['d'].append(train_dynamics['learning_rate_d'])
            
            # Update learning rate (only if not using adaptive LR)
            if self.adaptive_manager is None or not self.config.get('use_cosine_annealing', False):
                self.scheduler_g.step()
                self.scheduler_d.step()
                self.scheduler_f.step()
            
            # Save checkpoint (only on rank 0)
            if self.rank == 0:
                if (epoch + 1) % self.config['save_interval'] == 0:
                    checkpoint_path = self.checkpoint_dir / f"checkpoint_epoch_{epoch}.pth"
                    save_checkpoint(
                        checkpoint_path,
                        epoch,
                        self.global_step,
                        self.model_module,
                        self.optimizer_g,
                        self.optimizer_d,
                        self.optimizer_f,
                        current_loss
                    )
                    print(f"Checkpoint saved to {checkpoint_path}")
                
                # Save best model
                if current_loss < self.best_loss:
                    self.best_loss = current_loss
                    best_path = self.checkpoint_dir / "best_model.pth"
                    save_checkpoint(
                        best_path,
                        epoch,
                        self.global_step,
                        self.model_module,
                        self.optimizer_g,
                        self.optimizer_d,
                        self.optimizer_f,
                        current_loss
                    )
                    print(f"Best model saved with loss: {self.best_loss:.4f}")
                
                # Save plots and training data every 20 epochs (for resilience)
                if (epoch + 1) % 20 == 0:
                    print(f"\n[Epoch {epoch+1}] Saving intermediate plots and training data...")
                    self.plot_training_history()
                    self.save_training_summary()
                    self.save_training_history_json()
                    print(f"✓ Training data saved at epoch {epoch+1}")
        
        if self.rank == 0:
            self.total_training_time = time.time() - self.training_start_time
            print("\nTraining completed!")
            print(f"Total training time: {self.total_training_time/3600:.2f} hours ({self.total_training_time/60:.1f} minutes)")
            print(f"Average time per epoch: {np.mean(self.history['epoch_times']):.2f}s")
            
            # Generate and save final plots
            self.plot_training_history()
            self.save_training_summary()
            self.save_training_history_json()
    
    def plot_training_history(self):
        print("\nGenerating training plots...")
        
        epochs = range(self.start_epoch, len(self.history['train_losses']['g_total']) + self.start_epoch)
        has_val = len(self.history['val_losses']['g_total']) > 0
        
        # Create figure with subplots
        fig = plt.figure(figsize=(20, 12))
        
        # 1. Generator Loss
        ax1 = plt.subplot(3, 3, 1)
        ax1.plot(epochs, self.history['train_losses']['g_total'], 'b-', label='Train', linewidth=2)
        if has_val:
            ax1.plot(epochs, self.history['val_losses']['g_total'], 'r-', label='Validation', linewidth=2)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Generator Total Loss', fontsize=12, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Discriminator Loss
        ax2 = plt.subplot(3, 3, 2)
        ax2.plot(epochs, self.history['train_losses']['d_total'], 'b-', label='Train', linewidth=2)
        if has_val:
            ax2.plot(epochs, self.history['val_losses']['d_total'], 'r-', label='Validation', linewidth=2)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.set_title('Discriminator Total Loss', fontsize=12, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. L1 Loss
        ax3 = plt.subplot(3, 3, 3)
        ax3.plot(epochs, self.history['train_losses']['g_l1'], 'b-', label='Train', linewidth=2)
        if has_val:
            ax3.plot(epochs, self.history['val_losses']['g_l1'], 'r-', label='Validation', linewidth=2)
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Loss')
        ax3.set_title('L1 Reconstruction Loss', fontsize=12, fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Perceptual Loss
        ax4 = plt.subplot(3, 3, 4)
        ax4.plot(epochs, self.history['train_losses']['g_perceptual'], 'b-', label='Train', linewidth=2)
        if has_val:
            ax4.plot(epochs, self.history['val_losses']['g_perceptual'], 'r-', label='Validation', linewidth=2)
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Loss')
        ax4.set_title('Perceptual Loss', fontsize=12, fontweight='bold')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # 5. Style Loss
        ax5 = plt.subplot(3, 3, 5)
        ax5.plot(epochs, self.history['train_losses']['g_style'], 'b-', label='Train', linewidth=2)
        if has_val:
            ax5.plot(epochs, self.history['val_losses']['g_style'], 'r-', label='Validation', linewidth=2)
        ax5.set_xlabel('Epoch')
        ax5.set_ylabel('Loss')
        ax5.set_title('Style Loss', fontsize=12, fontweight='bold')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # 6. Adversarial Loss
        ax6 = plt.subplot(3, 3, 6)
        ax6.plot(epochs, self.history['train_losses']['g_adversarial'], 'b-', label='Train', linewidth=2)
        if has_val:
            ax6.plot(epochs, self.history['val_losses']['g_adversarial'], 'r-', label='Validation', linewidth=2)
        ax6.set_xlabel('Epoch')
        ax6.set_ylabel('Loss')
        ax6.set_title('Adversarial Loss', fontsize=12, fontweight='bold')
        ax6.legend()
        ax6.grid(True, alpha=0.3)
        
        # 7. PSNR Metrics (if validation exists)
        ax7 = plt.subplot(3, 3, 7)
        if has_val:
            ax7.plot(epochs, self.history['val_metrics']['psnr_full'], 'g-', label='Full Image', linewidth=2)
            ax7.plot(epochs, self.history['val_metrics']['psnr_masked'], 'orange', label='Masked Region', linewidth=2)
            ax7.set_xlabel('Epoch')
            ax7.set_ylabel('PSNR (dB)')
            ax7.set_title('PSNR Metrics', fontsize=12, fontweight='bold')
            ax7.legend()
            ax7.grid(True, alpha=0.3)
        else:
            ax7.text(0.5, 0.5, 'No validation data', ha='center', va='center', fontsize=12)
            ax7.axis('off')
        
        # 8. MAE Metrics (if validation exists)
        ax8 = plt.subplot(3, 3, 8)
        if has_val:
            ax8.plot(epochs, self.history['val_metrics']['mae_full'], 'g-', label='Full Image', linewidth=2)
            ax8.plot(epochs, self.history['val_metrics']['mae_masked'], 'orange', label='Masked Region', linewidth=2)
            ax8.set_xlabel('Epoch')
            ax8.set_ylabel('MAE')
            ax8.set_title('MAE Metrics', fontsize=12, fontweight='bold')
            ax8.legend()
            ax8.grid(True, alpha=0.3)
        else:
            ax8.text(0.5, 0.5, 'No validation data', ha='center', va='center', fontsize=12)
            ax8.axis('off')
        
        # 9. Learning Rates
        ax9 = plt.subplot(3, 3, 9)
        ax9.plot(epochs, self.history['learning_rates']['g'], 'b-', label='Generator', linewidth=2)
        ax9.plot(epochs, self.history['learning_rates']['d'], 'r-', label='Discriminator', linewidth=2)
        ax9.set_xlabel('Epoch')
        ax9.set_ylabel('Learning Rate')
        ax9.set_title('Learning Rate Schedule', fontsize=12, fontweight='bold')
        ax9.legend()
        ax9.grid(True, alpha=0.3)
        ax9.set_yscale('log')
        
        plt.suptitle('Training History', fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        
        # Save plot
        plot_path = self.checkpoint_dir / 'training_history.png'
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        print(f" Training history plot saved to {plot_path}")
        plt.close()
        
        # Also create a simplified plot for quick viewing
        self._plot_simplified_history(epochs, has_val)
    
    def _plot_simplified_history(self, epochs, has_val):
        """Create a simplified 2x2 plot for quick viewing"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Generator and Discriminator loss
        axes[0, 0].plot(epochs, self.history['train_losses']['g_total'], 'b-', label='G Train', linewidth=2)
        axes[0, 0].plot(epochs, self.history['train_losses']['d_total'], 'g-', label='D Train', linewidth=2)
        if has_val:
            axes[0, 0].plot(epochs, self.history['val_losses']['g_total'], 'b--', label='G Val', linewidth=2, alpha=0.7)
            axes[0, 0].plot(epochs, self.history['val_losses']['d_total'], 'g--', label='D Val', linewidth=2, alpha=0.7)
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Generator & Discriminator Loss', fontweight='bold')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Component losses
        axes[0, 1].plot(epochs, self.history['train_losses']['g_l1'], label='L1', linewidth=2)
        axes[0, 1].plot(epochs, self.history['train_losses']['g_perceptual'], label='Perceptual', linewidth=2)
        axes[0, 1].plot(epochs, self.history['train_losses']['g_adversarial'], label='Adversarial', linewidth=2)
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].set_title('Generator Component Losses (Train)', fontweight='bold')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Metrics
        if has_val:
            axes[1, 0].plot(epochs, self.history['val_metrics']['psnr_masked'], 'b-', label='PSNR', linewidth=2)
            ax2 = axes[1, 0].twinx()
            ax2.plot(epochs, self.history['val_metrics']['mae_masked'], 'r-', label='MAE', linewidth=2)
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('PSNR (dB)', color='b')
            ax2.set_ylabel('MAE', color='r')
            axes[1, 0].set_title('Validation Metrics (Masked Region)', fontweight='bold')
            axes[1, 0].tick_params(axis='y', labelcolor='b')
            ax2.tick_params(axis='y', labelcolor='r')
            axes[1, 0].grid(True, alpha=0.3)
        else:
            axes[1, 0].text(0.5, 0.5, 'No validation data', ha='center', va='center', fontsize=14)
            axes[1, 0].axis('off')
        
        # Epoch time
        mean_time = np.mean(self.history['epoch_times'])
        axes[1, 1].plot(epochs, self.history['epoch_times'], 'purple', linewidth=2)
        axes[1, 1].axhline(y=mean_time, color='r', linestyle='--', 
                          label=f'Mean: {mean_time:.1f}s', linewidth=2)
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Time (seconds)')
        axes[1, 1].set_title('Epoch Training Time', fontweight='bold')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.suptitle('Training Summary', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        plot_path = self.checkpoint_dir / 'training_summary.png'
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        print(f" Training summary plot saved to {plot_path}")
        plt.close()
    
    def save_training_summary(self):
        summary_path = self.checkpoint_dir / 'training_summary.txt'
        
        with open(summary_path, 'w') as f:
            f.write("="*70 + "\n")
            f.write("TRAINING SUMMARY\n")
            f.write("="*70 + "\n\n")
            
            # Training configuration
            f.write("Configuration:\n")
            f.write("-" * 50 + "\n")
            f.write(f"Image Size: {self.config['img_size']}x{self.config['img_size']}\n")
            f.write(f"Batch Size: {self.config['batch_size']}\n")
            f.write(f"Epochs: {self.config['num_epochs']}\n")
            f.write(f"Learning Rates: G={self.config['lr_g']}, D={self.config['lr_d']}, F={self.config['lr_f']}\n")
            f.write(f"Adaptive Hyperparams: {self.config.get('use_adaptive_hyperparams', False)}\n")
            f.write(f"Distributed Training: {self.is_distributed} (world_size={self.world_size})\n\n")
            
            # Training time
            f.write("Training Time:\n")
            f.write("-" * 50 + "\n")
            f.write(f"Total Time: {self.total_training_time/3600:.2f} hours ({self.total_training_time/60:.1f} minutes)\n")
            f.write(f"Average per Epoch: {np.mean(self.history['epoch_times']):.2f}s\n")
            f.write(f"Fastest Epoch: {np.min(self.history['epoch_times']):.2f}s\n")
            f.write(f"Slowest Epoch: {np.max(self.history['epoch_times']):.2f}s\n\n")
            
            # Final losses
            f.write("Final Losses (Last Epoch):\n")
            f.write("-" * 50 + "\n")
            f.write(f"Train G Total: {self.history['train_losses']['g_total'][-1]:.6f}\n")
            f.write(f"Train D Total: {self.history['train_losses']['d_total'][-1]:.6f}\n")
            f.write(f"Train L1: {self.history['train_losses']['g_l1'][-1]:.6f}\n")
            f.write(f"Train Perceptual: {self.history['train_losses']['g_perceptual'][-1]:.6f}\n")
            f.write(f"Train Style: {self.history['train_losses']['g_style'][-1]:.6f}\n")
            f.write(f"Train Adversarial: {self.history['train_losses']['g_adversarial'][-1]:.6f}\n\n")
            
            if len(self.history['val_losses']['g_total']) > 0:
                f.write("Validation Metrics (Last Epoch):\n")
                f.write("-" * 50 + "\n")
                f.write(f"Val G Total: {self.history['val_losses']['g_total'][-1]:.6f}\n")
                f.write(f"Val D Total: {self.history['val_losses']['d_total'][-1]:.6f}\n")
                f.write(f"PSNR (Full): {self.history['val_metrics']['psnr_full'][-1]:.2f} dB\n")
                f.write(f"PSNR (Masked): {self.history['val_metrics']['psnr_masked'][-1]:.2f} dB\n")
                f.write(f"MAE (Full): {self.history['val_metrics']['mae_full'][-1]:.6f}\n")
                f.write(f"MAE (Masked): {self.history['val_metrics']['mae_masked'][-1]:.6f}\n\n")
                
                # Best metrics
                best_psnr_idx = np.argmax(self.history['val_metrics']['psnr_masked'])
                best_mae_idx = np.argmin(self.history['val_metrics']['mae_masked'])
                f.write("Best Validation Metrics:\n")
                f.write("-" * 50 + "\n")
                f.write(f"Best PSNR: {self.history['val_metrics']['psnr_masked'][best_psnr_idx]:.2f} dB (Epoch {best_psnr_idx + self.start_epoch})\n")
                f.write(f"Best MAE: {self.history['val_metrics']['mae_masked'][best_mae_idx]:.6f} (Epoch {best_mae_idx + self.start_epoch})\n")
            
            f.write("\n" + "="*70 + "\n")
        
        print(f" Training summary saved to {summary_path}")
    
    def save_training_history_json(self):
        import json
        json_path = self.checkpoint_dir / 'training_history.json'
        with open(json_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        print(f" Training history (JSON) saved to {json_path}")


def get_default_config():
    return {
        # Data
        'train_dir': './data/train',
        'val_dir': './data/val',
        'test_dir': './data/test',
        'img_size': 256,
        'batch_size': 4,
        'num_workers': 4,
        
        # Training
        'num_epochs': 100,
        'lr_g': 0.0001,
        'lr_d': 0.0004,
        'lr_f': 0.0001,
        'lr_decay_step': 30,
        'lr_decay_gamma': 0.5,
        
        # Loss weights
        'lambda_l1': 1.0,
        'lambda_perceptual': 0.1,
        'lambda_style': 50.0,
        'lambda_adversarial': 0.01,
        'lambda_contrastive': 0.1,
        'lambda_tv': 0.0001,
        'temperature': 0.07,
        'gan_loss': 'hinge',
        
        # Checkpoints
        'checkpoint_dir': './checkpoints',
        'sample_dir': './samples',
        'save_interval': 5,
        'sample_interval': 1000,
        'resume': False,
        'checkpoint_path': None,
    }


def setup_distributed():
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
    else:
        rank = 0
        world_size = 1
        local_rank = 0
    
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend='nccl', init_method='env://', 
                               world_size=world_size, rank=rank)
        
    return rank, world_size, local_rank


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description='Train ARAC-Inpaint model')
    parser.add_argument('--train_dir', type=str, default='./data/train', help='Training data directory')
    parser.add_argument('--val_dir', type=str, default='./data/val', help='Validation data directory')
    parser.add_argument('--test_dir', type=str, default='./data/test', help='Test data directory')
    parser.add_argument('--config', type=str, default='config.json', help='Config JSON file')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    parser.add_argument('--epochs', type=int, default=None, help='Number of epochs (overrides config)')
    parser.add_argument('--batch_size', type=int, default=None, help='Batch size (overrides config)')
    parser.add_argument('--img_size', type=int, default=None, help='Image size (overrides config)')
    # Distributed training arguments
    parser.add_argument('--distributed', action='store_true', help='Enable distributed training')
    
    args = parser.parse_args()
    
    # Setup distributed training
    rank, world_size, local_rank = setup_distributed()
    
    # Load config
    config = get_default_config()
    if args.config and os.path.exists(args.config):
        with open(args.config, 'r') as f:
            loaded_config = json.load(f)
            config.update(loaded_config)

    else:
        print(f"Config file not found or not specified: {args.config}")
    
    # Update from command line (only if explicitly provided)
    if args.train_dir:
        config['train_dir'] = args.train_dir
    if args.val_dir:
        config['val_dir'] = args.val_dir
    if args.test_dir:
        config['test_dir'] = args.test_dir
    if args.resume:
        config['resume'] = True
        config['checkpoint_path'] = args.resume
    if args.epochs is not None:
        config['num_epochs'] = args.epochs
    if args.batch_size is not None:
        config['batch_size'] = args.batch_size
    if args.img_size is not None:
        config['img_size'] = args.img_size
    
    # Adjust batch size for distributed training
    if world_size > 1:
        config['batch_size'] = config['batch_size'] // world_size
    
    # Save config (only on rank 0)
    if rank == 0:
        os.makedirs(config['checkpoint_dir'], exist_ok=True)
        with open(os.path.join(config['checkpoint_dir'], 'config.json'), 'w') as f:
            json.dump(config, f, indent=4)
        
        print("Configuration:")
        print(json.dumps(config, indent=2))
    
    # Create dataloaders with distributed sampler
    train_loader, val_loader, test_loader = create_dataloaders(
        config['train_dir'],
        config.get('val_dir'),
        config.get('test_dir'),
        config['batch_size'],
        config['img_size'],
        config['num_workers'],
        distributed=(world_size > 1),
        rank=rank,
        world_size=world_size
    )
    
    if test_loader and rank == 0:
        print(f"Test samples: {len(test_loader.dataset)}")
    
    # Create trainer
    trainer = Trainer(config, rank=rank, world_size=world_size)
    
    try:
        # Train
        trainer.train(train_loader, val_loader)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
