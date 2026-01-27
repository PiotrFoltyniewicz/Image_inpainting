import torch
from torch.optim.optimizer import Optimizer
import math
from collections import defaultdict


class AdamGC(Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.5, 0.999), eps=1e-8,
                 weight_decay=0, use_gc=True, gc_conv_only=True):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                       use_gc=use_gc, gc_conv_only=gc_conv_only)
        super(AdamGC, self).__init__(params, defaults)
    
    def __setstate__(self, state):
        super(AdamGC, self).__setstate__(state)
        for group in self.param_groups:
            group.setdefault('use_gc', True)
            group.setdefault('gc_conv_only', True)
    
    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        
        for group in self.param_groups:
            beta1, beta2 = group['betas']
            
            for p in group['params']:
                if p.grad is None:
                    continue
                
                grad = p.grad
                
                # Gradient Centralization
                if group['use_gc']:
                    if group['gc_conv_only']:
                        # Only apply to conv layers (4D tensors)
                        if len(grad.shape) > 3:
                            grad = grad - grad.mean(dim=tuple(range(1, len(grad.shape))), keepdim=True)
                    else:
                        # Apply to all layers
                        if len(grad.shape) > 1:
                            grad = grad - grad.mean(dim=tuple(range(1, len(grad.shape))), keepdim=True)
                
                state = self.state[p]
                
                # State initialization
                if len(state) == 0:
                    state['step'] = 0
                    # Exponential moving average of gradient values
                    state['exp_avg'] = torch.zeros_like(p)
                    # Exponential moving average of squared gradient values
                    state['exp_avg_sq'] = torch.zeros_like(p)
                
                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                state['step'] += 1
                
                # Weight decay
                if group['weight_decay'] != 0:
                    grad = grad.add(p, alpha=group['weight_decay'])
                
                # Update biased first moment estimate
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                # Update biased second raw moment estimate
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                
                # Bias correction
                bias_correction1 = 1 - beta1 ** state['step']
                bias_correction2 = 1 - beta2 ** state['step']
                
                # Compute step size
                step_size = group['lr'] * math.sqrt(bias_correction2) / bias_correction1
                
                # Update parameters
                denom = exp_avg_sq.sqrt().add_(group['eps'])
                p.addcdiv_(exp_avg, denom, value=-step_size)
        
        return loss


class Lookahead(Optimizer):
    def __init__(self, optimizer, k=5, alpha=0.5):
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"Invalid slow update rate: {alpha}")
        if not k >= 1:
            raise ValueError(f"Invalid lookahead steps: {k}")
        
        self.optimizer = optimizer
        self.k = k
        self.alpha = alpha
        self.param_groups = self.optimizer.param_groups
        self.state = defaultdict(dict)
        self.fast_state = self.optimizer.state
        
        for group in self.param_groups:
            group["counter"] = 0
        
        self._backup_and_load_cache()
    
    def _backup_and_load_cache(self):
        for group in self.param_groups:
            for p in group['params']:
                param_state = self.state[p]
                param_state['slow_param'] = p.data.clone()
    
    def __getstate__(self):
        return {
            'state': self.state,
            'optimizer': self.optimizer,
            'alpha': self.alpha,
            'k': self.k,
        }
    
    def __setstate__(self, state):
        self.__dict__.update(state)
        self.param_groups = self.optimizer.param_groups
    
    @torch.no_grad()
    def step(self, closure=None):
        loss = self.optimizer.step(closure)
        
        for group in self.param_groups:
            group['counter'] += 1
            
            if group['counter'] >= self.k:
                group['counter'] = 0
                
                # Interpolate between slow and fast weights
                for p in group['params']:
                    if p.grad is None:
                        continue
                    param_state = self.state[p]
                    slow_param = param_state['slow_param']
                    
                    slow_param.add_(p.data - slow_param, alpha=self.alpha)
                    
                    p.data.copy_(slow_param)
        
        return loss
    
    def zero_grad(self):
        self.optimizer.zero_grad()
    
    def state_dict(self):
        fast_state_dict = self.optimizer.state_dict()
        slow_state = {
            (id(k) if isinstance(k, torch.Tensor) else k): v
            for k, v in self.state.items()
        }
        fast_state = fast_state_dict['state']
        param_groups = fast_state_dict['param_groups']
        return {
            'state': fast_state,
            'slow_state': slow_state,
            'param_groups': param_groups,
        }
    
    def load_state_dict(self, state_dict):
        slow_state_dict = {
            'state': state_dict['state'],
            'param_groups': state_dict['param_groups'],
        }
        self.optimizer.load_state_dict(slow_state_dict)
        self.state.update(state_dict['slow_state'])


def create_optimizer(params, lr, betas=(0.5, 0.999), weight_decay=0, 
                    lookahead_k=5, lookahead_alpha=0.5, use_gc=True, gc_conv_only=True):
    base_opt = AdamGC(params, lr=lr, betas=betas, weight_decay=weight_decay,
                     use_gc=use_gc, gc_conv_only=gc_conv_only)
    return Lookahead(base_opt, k=lookahead_k, alpha=lookahead_alpha)
