import torch
import numpy as np
from sklearn.neighbors import NearestNeighbors
from typing import Union, Tuple
import warnings


def estimate_intrinsic_dimension_twon(features: Union[torch.Tensor, np.ndarray], 
                                       k: int = 2) -> float:
    if isinstance(features, torch.Tensor):
        features = features.detach().cpu().numpy()
    
    # Flatten if needed (e.g., for image features)
    if features.ndim > 2:
        n_samples = features.shape[0]
        features = features.reshape(n_samples, -1)
    
    # Need at least k+1 samples
    if features.shape[0] <= k:
        return float(features.shape[1])  # Return ambient dimension
    
    # Find k+1 nearest neighbors (including the point itself)
    nbrs = NearestNeighbors(n_neighbors=k+1, algorithm='auto').fit(features)
    distances, _ = nbrs.kneighbors(features)
    
    # Remove self-distance (first column is always 0)
    distances = distances[:, 1:]
    
    # Compute ratio of k-th to 1st nearest neighbor distance
    # Add small epsilon to avoid division by zero
    epsilon = 1e-10
    mu = distances[:, -1] / (distances[:, 0] + epsilon)
    
    # Remove infinite or zero ratios
    mu = mu[np.isfinite(mu) & (mu > 0)]
    
    if len(mu) == 0:
        return float(features.shape[1])
    
    # Estimate intrinsic dimension using MLE on the mu distribution
    # ID = (sum(log(mu)))^(-1) * (n-1)
    log_mu = np.log(mu)
    intrinsic_dim = (len(mu) - 1) / np.sum(log_mu)
    
    # Clip to reasonable range
    intrinsic_dim = np.clip(intrinsic_dim, 1, features.shape[1])
    
    return float(intrinsic_dim)


def estimate_intrinsic_dimension_mle(features: Union[torch.Tensor, np.ndarray],
                                     k: int = 10) -> float:
    if isinstance(features, torch.Tensor):
        features = features.detach().cpu().numpy()
    
    if features.ndim > 2:
        n_samples = features.shape[0]
        features = features.reshape(n_samples, -1)
    
    if features.shape[0] <= k:
        return float(features.shape[1])
    
    # Find k nearest neighbors
    nbrs = NearestNeighbors(n_neighbors=k+1, algorithm='auto').fit(features)
    distances, _ = nbrs.kneighbors(features)
    
    # Remove self-distance
    distances = distances[:, 1:]
    
    # MLE estimate for each point
    epsilon = 1e-10
    r_k = distances[:, -1:] + epsilon  # Distance to k-th neighbor
    r_i = distances[:, :-1] + epsilon  # Distances to i-th neighbors
    
    # Local dimension estimate: m = k / sum(log(r_k/r_i))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        local_dims = k / np.sum(np.log(r_k / r_i), axis=1)
    
    # Remove invalid estimates
    local_dims = local_dims[np.isfinite(local_dims) & (local_dims > 0)]
    
    if len(local_dims) == 0:
        return float(features.shape[1])
    
    # Average local dimensions
    intrinsic_dim = np.mean(local_dims)
    intrinsic_dim = np.clip(intrinsic_dim, 1, features.shape[1])
    
    return float(intrinsic_dim)


def estimate_intrinsic_dimension_pca(features: Union[torch.Tensor, np.ndarray],
                                     variance_threshold: float = 0.95) -> Tuple[float, float]:
    if isinstance(features, torch.Tensor):
        features = features.detach().cpu().numpy()
    
    if features.ndim > 2:
        n_samples = features.shape[0]
        features = features.reshape(n_samples, -1)
    
    # Center the data
    features_centered = features - features.mean(axis=0)
    
    # Compute covariance matrix (use SVD for stability)
    try:
        # For efficiency, use svd on centered data directly
        if features_centered.shape[0] < features_centered.shape[1]:
            # More features than samples
            _, s, _ = np.linalg.svd(features_centered, full_matrices=False)
        else:
            # More samples than features
            _, s, _ = np.linalg.svd(features_centered.T, full_matrices=False)
        
        # Compute variance explained
        variance = (s ** 2) / (features.shape[0] - 1)
        total_variance = variance.sum()
        
        if total_variance == 0:
            return float(features.shape[1]), 0.0
        
        explained_variance_ratio = np.cumsum(variance) / total_variance
        
        # Find number of components needed
        intrinsic_dim = np.searchsorted(explained_variance_ratio, variance_threshold) + 1
        intrinsic_dim = min(intrinsic_dim, len(explained_variance_ratio))
        
        return float(intrinsic_dim), float(explained_variance_ratio[intrinsic_dim-1])
    
    except np.linalg.LinAlgError:
        return float(features.shape[1]), 0.0


def compute_model_intrinsic_dimensions(model, dataloader, device='cuda', 
                                       max_batches: int = 10) -> dict:
    model.eval()
    results = {}
    
    # Storage for features from each layer
    features_storage = {
        'input': [],
        'encoder': [],
        'bottleneck': [],
        'decoder': [],
        'output': []
    }
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            if batch_idx >= max_batches:
                break
            
            if isinstance(batch, (tuple, list)):
                images = batch[0].to(device)
            else:
                images = batch.to(device)
            
            
            features_storage['input'].append(images.cpu())
            
            try:
                if hasattr(model, 'get_features'):
                    feats = model.get_features(images)
                    for key, val in feats.items():
                        if key in features_storage:
                            features_storage[key].append(val.cpu())
                else:
                    output = model(images)
                    if isinstance(output, dict):
                        output = output.get('output', output.get('inpainted'))
                    features_storage['output'].append(output.cpu())
            except Exception as e:
                print(f"Warning: Could not extract features: {e}")
                break
    
    # Compute intrinsic dimensions for each layer
    for layer_name, features_list in features_storage.items():
        if len(features_list) == 0:
            continue
        
        # Concatenate all batches
        features = torch.cat(features_list, dim=0)
        
        # Compute ID using multiple methods
        try:
            id_twon = estimate_intrinsic_dimension_twon(features)
            id_mle = estimate_intrinsic_dimension_mle(features)
            id_pca, var_explained = estimate_intrinsic_dimension_pca(features)
            
            results[layer_name] = {
                'twon': id_twon,
                'mle': id_mle,
                'pca': id_pca,
                'pca_variance_explained': var_explained,
                'ambient_dim': int(np.prod(features.shape[1:])),
                'compression_ratio_twon': float(np.prod(features.shape[1:])) / max(id_twon, 1)
            }
        except Exception as e:
            print(f"Warning: Could not compute ID for {layer_name}: {e}")
    
    return results


def print_intrinsic_dimension_report(results: dict):
    print("\n" + "="*70)
    print("INTRINSIC DIMENSION ANALYSIS")
    print("="*70)
    
    for layer_name, metrics in results.items():
        print(f"\n{layer_name.upper()}:")
        print(f"  Ambient Dimension: {metrics['ambient_dim']}")
        print(f"  Intrinsic Dimension (TwoNN): {metrics['twon']:.2f}")
        print(f"  Intrinsic Dimension (MLE):   {metrics['mle']:.2f}")
        print(f"  Intrinsic Dimension (PCA):   {metrics['pca']:.0f} "
              f"({metrics['pca_variance_explained']*100:.1f}% variance)")
        print(f"  Compression Ratio: {metrics['compression_ratio_twon']:.1f}x")
    
    print("\n" + "="*70)
    print("INTERPRETATION:")
    print("- Lower ID = simpler representation (more structured/compressed)")
    print("- Higher ID = more complex representation (using more dimensions)")
    print("- High compression ratio = efficient representation")
    print("="*70 + "\n")
