import torch
import torchvision.utils as vutils
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import os


def save_checkpoint(filepath, epoch, global_step, model, optimizer_g, optimizer_d, optimizer_f, loss):
    checkpoint = {
        'epoch': epoch,
        'global_step': global_step,
        'generator_state_dict': model.generator.state_dict(),
        'discriminator_state_dict': model.discriminator.state_dict(),
        'feature_extractor_state_dict': model.feature_extractor.state_dict(),
        'optimizer_g_state_dict': optimizer_g.state_dict(),
        'optimizer_d_state_dict': optimizer_d.state_dict(),
        'optimizer_f_state_dict': optimizer_f.state_dict(),
        'best_loss': loss
    }
    torch.save(checkpoint, filepath)


def load_checkpoint(filepath, model, optimizer_g=None, optimizer_d=None, optimizer_f=None):
    if not os.path.exists(filepath):
        print(f"Checkpoint {filepath} not found")
        return None
    
    checkpoint = torch.load(filepath, map_location='cpu')
    
    model.generator.load_state_dict(checkpoint['generator_state_dict'])
    model.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
    model.feature_extractor.load_state_dict(checkpoint['feature_extractor_state_dict'])
    
    if optimizer_g is not None:
        optimizer_g.load_state_dict(checkpoint['optimizer_g_state_dict'])
    if optimizer_d is not None:
        optimizer_d.load_state_dict(checkpoint['optimizer_d_state_dict'])
    if optimizer_f is not None:
        optimizer_f.load_state_dict(checkpoint['optimizer_f_state_dict'])
    
    return checkpoint


def denormalize(tensor):
    return (tensor + 1) / 2


def visualize_results(ground_truth, masked_images, generated, masks, save_path=None):
    ground_truth = denormalize(ground_truth.cpu())
    masked_images = denormalize(masked_images.cpu())
    generated = denormalize(generated.cpu())
    masks = masks.cpu()
    
    # Create visualization
    n = ground_truth.size(0)
    
    fig, axes = plt.subplots(n, 4, figsize=(16, 4 * n))
    if n == 1:
        axes = axes.reshape(1, -1)
    
    titles = ['Ground Truth', 'Masked Input', 'Inpainted', 'Mask']
    
    for i in range(n):
        # Ground truth
        axes[i, 0].imshow(ground_truth[i].permute(1, 2, 0).detach().numpy())
        axes[i, 0].set_title(titles[0])
        axes[i, 0].axis('off')
        
        # Masked input
        axes[i, 1].imshow(masked_images[i].permute(1, 2, 0).detach().numpy())
        axes[i, 1].set_title(titles[1])
        axes[i, 1].axis('off')
        
        # Generated
        axes[i, 2].imshow(generated[i].permute(1, 2, 0).detach().numpy())
        axes[i, 2].set_title(titles[2])
        axes[i, 2].axis('off')
        
        # Mask
        axes[i, 3].imshow(masks[i, 0].detach().numpy(), cmap='gray')
        axes[i, 3].set_title(titles[3])
        axes[i, 3].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def calculate_psnr(img1, img2):
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    psnr = 20 * torch.log10(1.0 / torch.sqrt(mse))
    return psnr.item()


def calculate_mae(img1, img2, mask=None):
    if mask is not None:
        # Only calculate in masked region
        error = torch.abs(img1 - img2) * (1 - mask)
        mae = torch.sum(error) / torch.sum(1 - mask)
    else:
        mae = torch.mean(torch.abs(img1 - img2))
    return mae.item()


def compute_metrics(generated, ground_truth, mask):
    generated = generated.cpu()
    ground_truth = ground_truth.cpu()
    mask = mask.cpu()
    
    # Denormalize to [0, 1] for metrics
    generated = (generated + 1) / 2
    ground_truth = (ground_truth + 1) / 2
    
    batch_size = generated.size(0)
    
    psnr_total = 0
    mae_total = 0
    psnr_masked = 0
    mae_masked = 0
    
    for i in range(batch_size):
        # Full image metrics
        psnr_total += calculate_psnr(generated[i], ground_truth[i])
        mae_total += calculate_mae(generated[i], ground_truth[i])
        
        # Masked region metrics
        psnr_masked += calculate_psnr(
            generated[i] * (1 - mask[i]), 
            ground_truth[i] * (1 - mask[i])
        )
        mae_masked += calculate_mae(generated[i], ground_truth[i], mask[i])
    
    metrics = {
        'psnr_full': psnr_total / batch_size,
        'mae_full': mae_total / batch_size,
        'psnr_masked': psnr_masked / batch_size,
        'mae_masked': mae_masked / batch_size
    }
    
    return metrics


def save_model_for_inference(model, save_path):
    torch.save({
        'generator_state_dict': model.generator.state_dict()
    }, save_path)
    print(f"Generator saved to {save_path}")


def load_model_for_inference(model, checkpoint_path, device='cuda'):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.generator.load_state_dict(checkpoint['generator_state_dict'])
    model.generator.eval()
    print(f"Generator loaded from {checkpoint_path}")
    return model
