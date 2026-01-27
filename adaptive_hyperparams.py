import torch
import numpy as np
from typing import Dict, Optional
import math


class AdaptiveLossWeights:    
    def __init__(self, config: Dict, mode: str = 'magnitude'):
        """
        Args:
            config: Training configuration with initial lambda values
            mode: 'magnitude' (balance by loss magnitude) or 
                  'curriculum' (stage-based adjustment)
        """
        self.mode = mode
        self.config = config
        
        self.initial_weights = {
            'lambda_l1': config['lambda_l1'],
            'lambda_perceptual': config['lambda_perceptual'],
            'lambda_style': config['lambda_style'],
            'lambda_adversarial': config['lambda_adversarial'],
            'lambda_contrastive': config['lambda_contrastive'],
            'lambda_tv': config['lambda_tv'],
        }
        
        self.weights = self.initial_weights.copy()
        self.loss_ema = {key.replace('lambda_', ''): 1.0 for key in self.initial_weights.keys()}
        self.ema_decay = 0.9
        self.grad_ema = {key.replace('lambda_', ''): 1.0 for key in self.initial_weights.keys()}
        
    def update_magnitude_based(self, losses: Dict[str, float], epoch: int, total_epochs: int):
        for key, value in losses.items():
            if key in self.loss_ema:
                self.loss_ema[key] = self.ema_decay * self.loss_ema[key] + (1 - self.ema_decay) * abs(value)
        
        loss_magnitudes = np.array([self.loss_ema[key.replace('lambda_', '')] 
                                    for key in self.initial_weights.keys()])
        loss_magnitudes = np.clip(loss_magnitudes, 1e-8, None)
        
        target_scale = 1.0 / (loss_magnitudes + 1e-8)
        target_scale = target_scale / target_scale.mean()
        
        # Apply scaling with dampening (don't change too fast)
        alpha = 0.1  # Dampening factor
        for i, key in enumerate(self.initial_weights.keys()):
            current = self.weights[key]
            target = self.initial_weights[key] * target_scale[i]
            self.weights[key] = (1 - alpha) * current + alpha * target
        
        # Curriculum: reduce adversarial weight early, increase later
        progress = epoch / total_epochs
        if progress < 0.2:  # First 20% of training
            self.weights['lambda_adversarial'] *= 0.5  # Reduce adversarial
        elif progress > 0.5:  # After 50% of training
            self.weights['lambda_adversarial'] *= min(1.5, 1.0 + progress)  # Increase adversarial
    
    def update_curriculum_based(self, epoch: int, total_epochs: int):
        """Stage-based weight adjustment"""
        progress = epoch / total_epochs
        
        if progress < 0.3:  # Early stage: focus on reconstruction
            self.weights['lambda_l1'] = self.initial_weights['lambda_l1'] * 2.0
            self.weights['lambda_perceptual'] = self.initial_weights['lambda_perceptual'] * 1.5
            self.weights['lambda_adversarial'] = self.initial_weights['lambda_adversarial'] * 0.3
            self.weights['lambda_style'] = self.initial_weights['lambda_style'] * 0.5
        elif progress < 0.6:  # Middle stage: balanced
            self.weights = self.initial_weights.copy()
        else:  # Late stage: focus on realism
            self.weights['lambda_adversarial'] = self.initial_weights['lambda_adversarial'] * 1.5
            self.weights['lambda_style'] = self.initial_weights['lambda_style'] * 1.5
            self.weights['lambda_contrastive'] = self.initial_weights['lambda_contrastive'] * 1.2
            self.weights['lambda_l1'] = self.initial_weights['lambda_l1'] * 0.7
    
    def update(self, losses: Dict[str, float], epoch: int, total_epochs: int):
        if self.mode == 'magnitude':
            self.update_magnitude_based(losses, epoch, total_epochs)
        elif self.mode == 'curriculum':
            self.update_curriculum_based(epoch, total_epochs)
    
    def get_weights(self) -> Dict[str, float]:
        """Get current adaptive weights"""
        return self.weights.copy()


class CosineAnnealingWarmup:  
    def __init__(self, optimizer, max_lr: float, min_lr: float, 
                 total_epochs: int, warmup_epochs: int = 5):
        self.optimizer = optimizer
        self.max_lr = max_lr
        self.min_lr = min_lr
        self.total_epochs = total_epochs
        self.warmup_epochs = warmup_epochs
        self.current_epoch = 0
        
    def step(self):
        if self.current_epoch < self.warmup_epochs:
            # Linear warmup
            lr = self.max_lr * (self.current_epoch + 1) / self.warmup_epochs
        else:
            # Cosine annealing
            progress = (self.current_epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            lr = self.min_lr + (self.max_lr - self.min_lr) * 0.5 * (1 + math.cos(math.pi * progress))
        
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        
        self.current_epoch += 1
        return lr
    
    def get_last_lr(self):
        return [param_group['lr'] for param_group in self.optimizer.param_groups]


class TemperatureAnnealing:
    def __init__(self, initial_temp: float = 0.07, final_temp: float = 0.03, 
                 total_epochs: int = 100, warmup_epochs: int = 10):
        self.initial_temp = initial_temp
        self.final_temp = final_temp
        self.total_epochs = total_epochs
        self.warmup_epochs = warmup_epochs
        self.current_temp = initial_temp
        
    def step(self, epoch: int):
        if epoch < self.warmup_epochs:
            # Keep initial temperature during warmup
            self.current_temp = self.initial_temp
        else:
            # Exponential decay
            progress = (epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            self.current_temp = self.final_temp + (self.initial_temp - self.final_temp) * math.exp(-5 * progress)
        
        return self.current_temp
    
    def get_temperature(self):
        return self.current_temp


class CurriculumMaskScheduler:
    def __init__(self, initial_coverage: float = 0.1, final_coverage: float = 0.4,
                 total_epochs: int = 100, warmup_epochs: int = 20):
        """
        Args:
            initial_coverage: Initial mask coverage ratio (0.1 = 10% of image)
            final_coverage: Final mask coverage ratio (0.4 = 40% of image)
            total_epochs: Total training epochs
            warmup_epochs: Epochs to reach final difficulty
        """
        self.initial_coverage = initial_coverage
        self.final_coverage = final_coverage
        self.total_epochs = total_epochs
        self.warmup_epochs = warmup_epochs
        self.current_coverage = initial_coverage
        
    def step(self, epoch: int):
        if epoch < self.warmup_epochs:
            # Linear increase in difficulty
            progress = epoch / self.warmup_epochs
            self.current_coverage = self.initial_coverage + (self.final_coverage - self.initial_coverage) * progress
        else:
            # Stay at final difficulty
            self.current_coverage = self.final_coverage
        
        return self.current_coverage
    
    def get_coverage(self):
        return self.current_coverage
    
    def get_mask_params(self):
        img_size = 256
        target_pixels = int(img_size * img_size * self.current_coverage)
        
        avg_boxes = 2.5
        box_area = target_pixels / avg_boxes
        max_bbox_size = int(math.sqrt(box_area))
        max_bbox_size = np.clip(max_bbox_size, 32, 128)
        
        return {
            'max_bbox_size': max_bbox_size,
            'target_coverage': self.current_coverage
        }


class AdaptiveHyperparameterManager:
    def __init__(self, config: Dict, optimizers: Dict, total_epochs: int):
        self.config = config
        self.total_epochs = total_epochs
        
        # Initialize adaptive components
        adaptive_mode = config.get('adaptive_loss_mode', 'magnitude')  # 'magnitude', 'curriculum', or 'none'
        
        if adaptive_mode != 'none':
            self.loss_weight_adapter = AdaptiveLossWeights(config, mode=adaptive_mode)
        else:
            self.loss_weight_adapter = None
        
        # LR schedulers (if using adaptive)
        use_cosine = config.get('use_cosine_annealing', False)
        if use_cosine:
            warmup_epochs = config.get('warmup_epochs', 5)
            
            self.lr_scheduler_g = CosineAnnealingWarmup(
                optimizers['optimizer_g'],
                max_lr=config['lr_g'],
                min_lr=config['lr_g'] * 0.01,
                total_epochs=total_epochs,
                warmup_epochs=warmup_epochs
            )
            self.lr_scheduler_d = CosineAnnealingWarmup(
                optimizers['optimizer_d'],
                max_lr=config['lr_d'],
                min_lr=config['lr_d'] * 0.01,
                total_epochs=total_epochs,
                warmup_epochs=warmup_epochs
            )
            self.lr_scheduler_f = CosineAnnealingWarmup(
                optimizers['optimizer_f'],
                max_lr=config['lr_f'],
                min_lr=config['lr_f'] * 0.01,
                total_epochs=total_epochs,
                warmup_epochs=warmup_epochs
            )
        else:
            self.lr_scheduler_g = None
            self.lr_scheduler_d = None
            self.lr_scheduler_f = None
        
        use_temp_annealing = config.get('use_temperature_annealing', False)
        if use_temp_annealing:
            self.temp_scheduler = TemperatureAnnealing(
                initial_temp=config.get('temperature', 0.07),
                final_temp=config.get('final_temperature', 0.03),
                total_epochs=total_epochs,
                warmup_epochs=config.get('warmup_epochs', 10)
            )
        else:
            self.temp_scheduler = None
        
        use_curriculum = config.get('use_curriculum_masks', False)
        if use_curriculum:
            self.curriculum_scheduler = CurriculumMaskScheduler(
                initial_coverage=config.get('initial_mask_coverage', 0.1),
                final_coverage=config.get('final_mask_coverage', 0.4),
                total_epochs=total_epochs,
                warmup_epochs=config.get('curriculum_warmup_epochs', 20)
            )
        else:
            self.curriculum_scheduler = None
    
    def step(self, epoch: int, losses: Optional[Dict[str, float]] = None):
        current_params = {}
        
        # Update loss weights
        if self.loss_weight_adapter is not None and losses is not None:
            self.loss_weight_adapter.update(losses, epoch, self.total_epochs)
            current_params['loss_weights'] = self.loss_weight_adapter.get_weights()
        
        # Update learning rates
        if self.lr_scheduler_g is not None:
            lr_g = self.lr_scheduler_g.step()
            lr_d = self.lr_scheduler_d.step()
            lr_f = self.lr_scheduler_f.step()
            current_params['lr_g'] = lr_g
            current_params['lr_d'] = lr_d
            current_params['lr_f'] = lr_f
        
        # Update temperature
        if self.temp_scheduler is not None:
            temp = self.temp_scheduler.step(epoch)
            current_params['temperature'] = temp
        
        # Update curriculum
        if self.curriculum_scheduler is not None:
            coverage = self.curriculum_scheduler.step(epoch)
            mask_params = self.curriculum_scheduler.get_mask_params()
            current_params['mask_coverage'] = coverage
            current_params['mask_params'] = mask_params
        
        return current_params
    
    def get_current_config(self):
        config = self.config.copy()
        
        if self.loss_weight_adapter is not None:
            config.update(self.loss_weight_adapter.get_weights())
        
        if self.temp_scheduler is not None:
            config['temperature'] = self.temp_scheduler.get_temperature()
        
        return config
