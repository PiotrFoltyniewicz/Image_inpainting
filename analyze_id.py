import torch
import argparse
import json
from pathlib import Path

from model import ARACInpaintModel
from dataset import create_dataloaders
from intrinsic_dimension import (
    estimate_intrinsic_dimension_twon,
    estimate_intrinsic_dimension_mle, 
    estimate_intrinsic_dimension_pca,
    print_intrinsic_dimension_report
)


def analyze_model_features(model, dataloader, device, max_batches=10):
    model.eval()
    
    # Storage for features
    all_features = {
        'input_images': [],
        'masked_images': [],
        'generated_images': []
    }
    
    print(f"Collecting features from {max_batches} batches...")
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            if batch_idx >= max_batches:
                break
            
            # Unpack batch (dataset returns dict)
            if isinstance(batch, dict):
                images = batch['image'].to(device)
                masks = batch['mask'].to(device)
                masked_images = batch['masked_image'].to(device)
            elif isinstance(batch, (tuple, list)):
                images = batch[0].to(device)
                masks = batch[1].to(device) if len(batch) > 1 else None
                # Create mask if not provided
                if masks is None:
                    B, C, H, W = images.shape
                    masks = torch.zeros(B, 1, H, W, device=device)
                    h_start = H // 4
                    w_start = W // 4
                    masks[:, :, h_start:h_start+H//2, w_start:w_start+W//2] = 1.0
                masked_images = images * (1 - masks)
            else:
                images = batch.to(device)
                masks = None
                B, C, H, W = images.shape
                masks = torch.zeros(B, 1, H, W, device=device)
                h_start = H // 4
                w_start = W // 4
                masks[:, :, h_start:h_start+H//2, w_start:w_start+W//2] = 1.0
                masked_images = images * (1 - masks)
            
            # Forward pass
            output = model(masked_images, masks)
            
            # Handle tuple output from model
            if isinstance(output, tuple):
                output, generated = output
            else:
                generated = output
            
            # Store features
            all_features['input_images'].append(images.cpu())
            all_features['masked_images'].append(masked_images.cpu())
            all_features['generated_images'].append(generated.cpu())
            
            if batch_idx % 5 == 0:
                print(f"  Processed batch {batch_idx+1}/{max_batches}")
    
    # Concatenate all batches
    for key in all_features:
        all_features[key] = torch.cat(all_features[key], dim=0)
    
    return all_features


def compute_id_for_features(features_dict):
    results = {}
    
    print("\nComputing intrinsic dimensions...")
    
    for name, features in features_dict.items():
        print(f"  Analyzing {name}...")
        
        # Flatten spatial dimensions
        B = features.shape[0]
        features_flat = features.reshape(B, -1)
        
        try:
            # Compute ID with different methods
            id_twon = estimate_intrinsic_dimension_twon(features_flat)
            id_mle = estimate_intrinsic_dimension_mle(features_flat, k=min(10, B-1))
            id_pca, var_explained = estimate_intrinsic_dimension_pca(features_flat)
            
            ambient_dim = features_flat.shape[1]
            
            results[name] = {
                'twon': id_twon,
                'mle': id_mle,
                'pca': id_pca,
                'pca_variance_explained': var_explained,
                'ambient_dim': ambient_dim,
                'compression_ratio_twon': ambient_dim / max(id_twon, 1)
            }
            
        except Exception as e:
            print(f"    Warning: Could not compute ID for {name}: {e}")
            results[name] = {'error': str(e)}
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Analyze intrinsic dimensions of model features')
    parser.add_argument('--config', type=str, default='config.json',
                       help='Path to config file')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to model checkpoint (optional)')
    parser.add_argument('--max_batches', type=int, default=10,
                       help='Number of batches to analyze')
    parser.add_argument('--output', type=str, default='intrinsic_dimensions.json',
                       help='Output JSON file')
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = json.load(f)
    
    print("="*70)
    print("INTRINSIC DIMENSION ANALYSIS")
    print("="*70)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create model
    print("\nLoading model...")
    model = ARACInpaintModel().to(device)
    
    # Load checkpoint if provided
    if args.checkpoint and Path(args.checkpoint).exists():
        print(f"Loading checkpoint: {args.checkpoint}")
        checkpoint = torch.load(args.checkpoint, map_location=device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print("Checkpoint loaded successfully")
    else:
        print("Using randomly initialized model")
    
    # Create dataloader
    print("\nLoading data...")
    train_loader, val_loader, test_loader = create_dataloaders(
        train_dir=config['train_dir'],
        val_dir=config['val_dir'],
        img_size=config['img_size'],
        batch_size=min(config['batch_size'], 16),  # Smaller batch for analysis
        num_workers=0  # Simpler for analysis
    )
    
    print(f"Loaded {len(val_loader.dataset)} validation images")
    
    # Analyze features
    features = analyze_model_features(model, val_loader, device, args.max_batches)
    
    # Compute intrinsic dimensions
    results = compute_id_for_features(features)
    
    # Print results
    print_intrinsic_dimension_report(results)
    
    # Additional insights
    print("INSIGHTS:")
    
    if 'generated_images' in results and 'input_images' in results:
        gen_id = results['generated_images'].get('twon', 0)
        inp_id = results['input_images'].get('twon', 0)
        
        if gen_id > 0 and inp_id > 0:
            if gen_id < inp_id * 0.8:
                print("✓ Generated images are SIMPLER than input (good - model learned compression)")
            elif gen_id > inp_id * 1.2:
                print("⚠ Generated images are MORE COMPLEX than input (possible overfitting)")
            else:
                print("✓ Generated images have similar complexity to input (healthy)")
    
    # Save results
    output_path = Path(args.output)
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {output_path}")
    
    print("="*70)


if __name__ == '__main__':
    main()
