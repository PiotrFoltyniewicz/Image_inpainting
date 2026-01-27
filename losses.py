import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class PerceptualLoss(nn.Module):
    def __init__(self):
        super(PerceptualLoss, self).__init__()
        vgg = models.vgg16(weights=None).features
        
        # Use features from multiple layers
        self.slice1 = nn.Sequential(*list(vgg[:4]))   # relu1_2
        self.slice2 = nn.Sequential(*list(vgg[4:9]))  # relu2_2
        self.slice3 = nn.Sequential(*list(vgg[9:16])) # relu3_3
        self.slice4 = nn.Sequential(*list(vgg[16:23])) # relu4_3
        
        # Freeze parameters
        for param in self.parameters():
            param.requires_grad = False
            
    def forward(self, x, y):
        # Disable autocast and convert to float32 to match VGG weights
        with torch.amp.autocast('cuda', enabled=False):
            x = x.float()
            y = y.float()
            
            # Ensure VGG model is on the same device as input
            if x.device != next(self.slice1.parameters()).device:
                self.slice1 = self.slice1.to(x.device)
                self.slice2 = self.slice2.to(x.device)
                self.slice3 = self.slice3.to(x.device)
                self.slice4 = self.slice4.to(x.device)
            
            # Normalize inputs to VGG range
            x = (x + 1) / 2  # [-1, 1] to [0, 1]
            y = (y + 1) / 2
            
            # Extract features
            x1, y1 = self.slice1(x), self.slice1(y)
            x2, y2 = self.slice2(x1), self.slice2(y1)
            x3, y3 = self.slice3(x2), self.slice3(y2)
            x4, y4 = self.slice4(x3), self.slice4(y3)
        
            # Compute L1 loss at each layer
            loss = (F.l1_loss(x1, y1) + 
                    F.l1_loss(x2, y2) + 
                    F.l1_loss(x3, y3) + 
                    F.l1_loss(x4, y4))
        
        return loss


class StyleLoss(nn.Module):
    def __init__(self):
        super(StyleLoss, self).__init__()
        vgg = models.vgg16(weights=None).features
        
        self.slice1 = nn.Sequential(*list(vgg[:4]))
        self.slice2 = nn.Sequential(*list(vgg[4:9]))
        self.slice3 = nn.Sequential(*list(vgg[9:16]))
        
        for param in self.parameters():
            param.requires_grad = False
            
    def gram_matrix(self, x):
        b, c, h, w = x.size()
        features = x.view(b, c, h * w)
        gram = torch.bmm(features, features.transpose(1, 2))
        return gram / (c * h * w)
    
    def forward(self, x, y):
        # Disable autocast and convert to float32 to match VGG weights
        with torch.amp.autocast('cuda', enabled=False):
            x = x.float()
            y = y.float()
            
            # Ensure VGG model is on the same device as input
            if x.device != next(self.slice1.parameters()).device:
                self.slice1 = self.slice1.to(x.device)
                self.slice2 = self.slice2.to(x.device)
                self.slice3 = self.slice3.to(x.device)
            
            x = (x + 1) / 2
            y = (y + 1) / 2
            
            x1, y1 = self.slice1(x), self.slice1(y)
            x2, y2 = self.slice2(x1), self.slice2(y1)
            x3, y3 = self.slice3(x2), self.slice3(y2)
            
            loss = (F.l1_loss(self.gram_matrix(x1), self.gram_matrix(y1)) +
                    F.l1_loss(self.gram_matrix(x2), self.gram_matrix(y2)) +
                    F.l1_loss(self.gram_matrix(x3), self.gram_matrix(y3)))
        
        return loss


class ContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super(ContrastiveLoss, self).__init__()
        self.temperature = temperature
        
    def forward(self, embeddings1, embeddings2):
        # Normalize embeddings
        embeddings1 = F.normalize(embeddings1, dim=1)
        embeddings2 = F.normalize(embeddings2, dim=1)
        
        # Compute similarity matrix
        similarity = torch.matmul(embeddings1, embeddings2.T) / self.temperature
        
        # Create labels (diagonal should be positive pairs)
        batch_size = embeddings1.size(0)
        labels = torch.arange(batch_size).to(embeddings1.device)
        
        # Cross entropy loss (both directions)
        loss_i2j = F.cross_entropy(similarity, labels)
        loss_j2i = F.cross_entropy(similarity.T, labels)
        
        loss = (loss_i2j + loss_j2i) / 2
        return loss


class AdversarialLoss(nn.Module):
    def __init__(self, loss_type='hinge'):
        super(AdversarialLoss, self).__init__()
        self.loss_type = loss_type
        
    def forward(self, pred, is_real):
        if self.loss_type == 'hinge':
            if is_real:
                loss = torch.mean(F.relu(1.0 - pred))
            else:
                loss = torch.mean(F.relu(1.0 + pred))
        elif self.loss_type == 'lsgan':
            if is_real:
                loss = torch.mean((pred - 1) ** 2)
            else:
                loss = torch.mean(pred ** 2)
        else:  # vanilla
            if is_real:
                loss = F.binary_cross_entropy_with_logits(pred, torch.ones_like(pred))
            else:
                loss = F.binary_cross_entropy_with_logits(pred, torch.zeros_like(pred))
        
        return loss


class TotalVariationLoss(nn.Module):
    def __init__(self):
        super(TotalVariationLoss, self).__init__()
        
    def forward(self, x):
        batch_size, _, h, w = x.size()
        tv_h = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]).sum()
        tv_w = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]).sum()
        return (tv_h + tv_w) / (batch_size * h * w)


class CompositeLoss(nn.Module):
    def __init__(self, config):
        super(CompositeLoss, self).__init__()
        self.config = config
        
        # Initialize loss functions
        self.l1_loss = nn.L1Loss()
        self.perceptual_loss = PerceptualLoss()
        self.style_loss = StyleLoss()
        self.contrastive_loss = ContrastiveLoss(temperature=config.get('temperature', 0.07))
        self.adversarial_loss = AdversarialLoss(loss_type=config.get('gan_loss', 'hinge'))
        self.tv_loss = TotalVariationLoss()
        
        # Loss weights
        self.lambda_l1 = config.get('lambda_l1', 1.0)
        self.lambda_perceptual = config.get('lambda_perceptual', 0.1)
        self.lambda_style = config.get('lambda_style', 50.0)
        self.lambda_adversarial = config.get('lambda_adversarial', 0.01)
        self.lambda_contrastive = config.get('lambda_contrastive', 0.1)
        self.lambda_tv = config.get('lambda_tv', 0.0001)
    
    def update_weights(self, config):
        self.lambda_l1 = config.get('lambda_l1', self.lambda_l1)
        self.lambda_perceptual = config.get('lambda_perceptual', self.lambda_perceptual)
        self.lambda_style = config.get('lambda_style', self.lambda_style)
        self.lambda_adversarial = config.get('lambda_adversarial', self.lambda_adversarial)
        self.lambda_contrastive = config.get('lambda_contrastive', self.lambda_contrastive)
        self.lambda_tv = config.get('lambda_tv', self.lambda_tv)
        
        # Update temperature if it changed
        new_temp = config.get('temperature', None)
        if new_temp is not None and hasattr(self.contrastive_loss, 'temperature'):
            self.contrastive_loss.temperature = new_temp
        
    def compute_generator_loss(self, generated, ground_truth, mask, 
                               disc_preds, embeddings_gen, embeddings_gt):
        losses = {}
        
        # L1 loss (weighted by mask)
        losses['l1'] = self.l1_loss(generated * (1 - mask), ground_truth * (1 - mask))
        
        # Perceptual loss
        losses['perceptual'] = self.perceptual_loss(generated, ground_truth)
        
        # Style loss
        losses['style'] = self.style_loss(generated, ground_truth)
        
        # Adversarial loss (fool discriminator)
        losses['adversarial'] = 0
        for pred in disc_preds:
            losses['adversarial'] += self.adversarial_loss(pred, is_real=True)
        losses['adversarial'] /= len(disc_preds)
        
        # Contrastive loss
        if embeddings_gen is not None and embeddings_gt is not None:
            losses['contrastive'] = self.contrastive_loss(embeddings_gen, embeddings_gt)
        else:
            losses['contrastive'] = torch.tensor(0.0).to(generated.device)
        
        # Total variation loss
        losses['tv'] = self.tv_loss(generated)
        
        # Total loss
        total_loss = (
            self.lambda_l1 * losses['l1'] +
            self.lambda_perceptual * losses['perceptual'] +
            self.lambda_style * losses['style'] +
            self.lambda_adversarial * losses['adversarial'] +
            self.lambda_contrastive * losses['contrastive'] +
            self.lambda_tv * losses['tv']
        )
        
        losses['total'] = total_loss
        return losses
    
    def compute_discriminator_loss(self, real_preds, fake_preds):
        loss_real = 0
        loss_fake = 0
        
        for real_pred in real_preds:
            loss_real += self.adversarial_loss(real_pred, is_real=True)
        
        for fake_pred in fake_preds:
            loss_fake += self.adversarial_loss(fake_pred, is_real=False)
        
        loss_real /= len(real_preds)
        loss_fake /= len(fake_preds)
        
        total_loss = (loss_real + loss_fake) / 2
        
        return {
            'real': loss_real,
            'fake': loss_fake,
            'total': total_loss
        }
