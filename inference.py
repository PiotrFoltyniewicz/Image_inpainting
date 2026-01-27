import torch
import argparse
from pathlib import Path
from PIL import Image
import numpy as np
from torchvision import transforms
import matplotlib.pyplot as plt
from tqdm import tqdm

from model import ARACInpaintModel
from utils import load_checkpoint, visualize_results, compute_metrics, denormalize
from dataset import RandomMaskGenerator


class Inpainter:
    def __init__(self, checkpoint_path, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Load model
        self.model = ARACInpaintModel().to(self.device)
        load_checkpoint(checkpoint_path, self.model)
        self.model.eval()
        
        # Transforms
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
        self.to_pil = transforms.ToPILImage()
        self.mask_generator = RandomMaskGenerator(256)
    
    @torch.no_grad()
    def inpaint(self, image, mask=None, measure_time=False):
        import time
        timing = {} if measure_time else None
        
        if measure_time:
            start_total = time.time()
        
        # Load image
        if measure_time:
            start = time.time()
        
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert('RGB')
        
        # Transform image
        img_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        if measure_time:
            timing['preprocessing'] = time.time() - start
        
        # Handle mask
        if measure_time:
            start = time.time()
        
        if mask is None:
            # Generate random mask
            mask_np = self.mask_generator.generate_mixed_mask()
            mask_tensor = torch.from_numpy(mask_np).unsqueeze(0).unsqueeze(0).float().to(self.device)
        elif isinstance(mask, (str, Path)):
            # Load mask from file
            mask_img = Image.open(mask).convert('L')
            mask_img = mask_img.resize((256, 256))
            mask_np = np.array(mask_img) / 255.0
            mask_tensor = torch.from_numpy(mask_np).unsqueeze(0).unsqueeze(0).float().to(self.device)
        elif isinstance(mask, np.ndarray):
            mask_tensor = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).float().to(self.device)
        else:
            mask_tensor = mask.to(self.device)
        
        # Create masked image
        masked_img = img_tensor * mask_tensor
        
        if measure_time:
            timing['mask_generation'] = time.time() - start
        
        # Inpaint (THE ACTUAL INFERENCE)
        if measure_time:
            start = time.time()
            # Warm up GPU if first run
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
        
        output, _ = self.model(masked_img, mask_tensor)
        
        if measure_time:
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            timing['inference'] = time.time() - start
        
        # Denormalize and convert to PIL
        if measure_time:
            start = time.time()
        
        output_cpu = output.cpu()
        output_denorm = denormalize(output_cpu).squeeze(0)
        output_pil = self.to_pil(output_denorm)
        
        if measure_time:
            timing['postprocessing'] = time.time() - start
            timing['total'] = time.time() - start_total
        
        if measure_time:
            return output_pil, img_tensor.cpu(), masked_img.cpu(), output_cpu, mask_tensor.cpu(), timing
        else:
            return output_pil, img_tensor.cpu(), masked_img.cpu(), output_cpu, mask_tensor.cpu()
    
    def inpaint_batch(self, image_dir, output_dir, mask_dir=None, measure_time=True):
        import time
        
        image_dir = Path(image_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Get image files
        image_files = []
        for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
            image_files.extend(list(image_dir.glob(f'*{ext}')))
        
        print(f"Found {len(image_files)} images")
        
        total_inference_time = 0
        inference_times = []
        
        batch_start = time.time()
        
        for img_path in tqdm(image_files, desc="Inpainting"):
            # Check for corresponding mask
            mask_path = None
            if mask_dir:
                mask_path = Path(mask_dir) / img_path.name
                if not mask_path.exists():
                    mask_path = None
            
            # Inpaint
            if measure_time:
                result, gt, masked, output, mask, timing = self.inpaint(img_path, mask_path, measure_time=True)
                inference_times.append(timing['inference'])
                total_inference_time += timing['inference']
            else:
                result, gt, masked, output, mask = self.inpaint(img_path, mask_path)
            
            # Save result
            result.save(output_dir / f"result_{img_path.name}")
            
            # Save visualization
            visualize_results(
                gt, masked, output, mask,
                save_path=output_dir / f"viz_{img_path.stem}.png"
            )
        
        total_time = time.time() - batch_start
        
        if measure_time:
            print(f"\n{'='*60}")
            print("INFERENCE TIMING REPORT")
            print(f"{'='*60}")
            print(f"Total images processed: {len(image_files)}")
            print(f"Total time: {total_time:.2f}s ({total_time/60:.2f} minutes)")
            print(f"Total inference time: {total_inference_time:.2f}s")
            print(f"Average inference per image: {np.mean(inference_times)*1000:.2f}ms")
            print(f"Fastest inference: {np.min(inference_times)*1000:.2f}ms")
            print(f"Slowest inference: {np.max(inference_times)*1000:.2f}ms")
            print(f"Throughput: {len(image_files)/total_time:.2f} images/second")
            print(f"FPS (inference only): {1.0/np.mean(inference_times):.2f}")
            print(f"{'='*60}")
            
            # Save timing report
            timing_path = output_dir / 'inference_timing.txt'
            with open(timing_path, 'w') as f:
                f.write("INFERENCE TIMING REPORT\n")
                f.write("="*60 + "\n")
                f.write(f"Total images processed: {len(image_files)}\n")
                f.write(f"Total time: {total_time:.2f}s ({total_time/60:.2f} minutes)\n")
                f.write(f"Total inference time: {total_inference_time:.2f}s\n")
                f.write(f"Average inference per image: {np.mean(inference_times)*1000:.2f}ms\n")
                f.write(f"Fastest inference: {np.min(inference_times)*1000:.2f}ms\n")
                f.write(f"Slowest inference: {np.max(inference_times)*1000:.2f}ms\n")
                f.write(f"Throughput: {len(image_files)/total_time:.2f} images/second\n")
                f.write(f"FPS (inference only): {1.0/np.mean(inference_times):.2f}\n")
            print(f"✓ Timing report saved to {timing_path}")


def evaluate_on_dataset(checkpoint_path, data_dir, num_samples=None, device='cuda',
                        num_visualizations=20, output_dir='./results', batch_size=8):
    
    # Load model
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    model = ARACInpaintModel().to(device)
    load_checkpoint(checkpoint_path, model)
    model.eval()
    
    # Transforms
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    mask_generator = RandomMaskGenerator(256)
    
    # Get image files
    data_dir = Path(data_dir)
    image_files = []
    for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
        image_files.extend(list(data_dir.glob(f'*{ext}')))
    
    # Sample random images if num_samples is specified
    if num_samples and len(image_files) > num_samples:
        import random
        image_files = random.sample(image_files, num_samples)
    
    print(f"Evaluating on {len(image_files)} images (batch_size={batch_size})")
    print(f"Saving {min(num_visualizations, len(image_files))} sample visualizations to {output_dir}")
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Metrics
    total_metrics = {
        'psnr_full': 0,
        'mae_full': 0,
        'psnr_masked': 0,
        'mae_masked': 0
    }
    
    # Select random indices for visualizations
    import random
    viz_indices = set(random.sample(range(len(image_files)), min(num_visualizations, len(image_files))))
    
    # Process in batches
    num_processed = 0
    with torch.no_grad():
        for batch_start in tqdm(range(0, len(image_files), batch_size), desc="Processing batches"):
            batch_end = min(batch_start + batch_size, len(image_files))
            batch_files = image_files[batch_start:batch_end]
            
            # Load batch
            images = []
            masks = []
            valid_indices = []
            
            for i, img_path in enumerate(batch_files):
                try:
                    img = Image.open(img_path).convert('RGB')
                    img_tensor = transform(img)
                    mask_np = mask_generator.generate_mixed_mask()
                    mask_tensor = torch.from_numpy(mask_np).float()
                    
                    images.append(img_tensor)
                    masks.append(mask_tensor)
                    valid_indices.append(batch_start + i)
                except Exception as e:
                    print(f"\nError loading {img_path}: {e}")
                    continue
            
            if len(images) == 0:
                continue
            
            # Stack into batch
            images_batch = torch.stack(images).to(device)
            masks_batch = torch.stack(masks).unsqueeze(1).to(device)
            masked_images = images_batch * masks_batch
            
            # Inference
            outputs, _ = model(masked_images, masks_batch)
            
            # Compute metrics for each image in batch
            for i, idx in enumerate(valid_indices):
                try:
                    metrics = compute_metrics(
                        outputs[i:i+1].cpu(), 
                        images_batch[i:i+1].cpu(), 
                        masks_batch[i:i+1].cpu()
                    )
                    
                    for key in total_metrics:
                        total_metrics[key] += metrics[key]
                    
                    num_processed += 1
                    
                    # Save visualization for selected samples only
                    if idx in viz_indices:
                        viz_path = output_path / f"sample_{idx:04d}.png"
                        visualize_results(
                            images_batch[i:i+1].cpu(), 
                            masked_images[i:i+1].cpu(), 
                            outputs[i:i+1].cpu(), 
                            masks_batch[i:i+1].cpu(), 
                            save_path=viz_path
                        )
                
                except Exception as e:
                    print(f"\nError processing image at index {idx}: {e}")
                    continue
    
    # Average metrics
    if num_processed == 0:
        print("No images were successfully processed!")
        return None
    
    avg_metrics = {key: value / num_processed for key, value in total_metrics.items()}
    
    # Save metrics to file
    metrics_path = output_path / 'evaluation_metrics.txt'
    with open(metrics_path, 'w') as f:
        f.write("="*50 + "\n")
        f.write("Evaluation Results\n")
        f.write("="*50 + "\n")
        f.write(f"Dataset: {data_dir}\n")
        f.write(f"Number of images: {num_processed}\n")
        f.write(f"Checkpoint: {checkpoint_path}\n")
        f.write("\n")
        f.write(f"PSNR (full image): {avg_metrics['psnr_full']:.2f} dB\n")
        f.write(f"MAE (full image): {avg_metrics['mae_full']:.4f}\n")
        f.write(f"PSNR (masked region): {avg_metrics['psnr_masked']:.2f} dB\n")
        f.write(f"MAE (masked region): {avg_metrics['mae_masked']:.4f}\n")
        f.write("="*50 + "\n")
    
    print("\n" + "="*50)
    print("Evaluation Results:")
    print("="*50)
    print(f"PSNR (full image): {avg_metrics['psnr_full']:.2f} dB")
    print(f"MAE (full image): {avg_metrics['mae_full']:.4f}")
    print(f"PSNR (masked region): {avg_metrics['psnr_masked']:.2f} dB")
    print(f"MAE (masked region): {avg_metrics['mae_masked']:.4f}")
    print("="*50)
    print(f" Metrics saved to {metrics_path}")
    print(f" {len(viz_indices)} sample visualizations saved to {output_path}")
    
    return avg_metrics


def main():
    parser = argparse.ArgumentParser(description='Inpaint images using ARAC-Inpaint model')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--image', type=str, help='Path to single image')
    parser.add_argument('--mask', type=str, default=None, help='Path to mask (optional)')
    parser.add_argument('--image_dir', type=str, default='./data/test', help='Directory containing images (default: ./data/test)')
    parser.add_argument('--output_dir', type=str, default='./results', help='Output directory')
    parser.add_argument('--mask_dir', type=str, default=None, help='Directory containing masks')
    parser.add_argument('--evaluate', action='store_true', help='Evaluate on dataset')
    parser.add_argument('--num_samples', type=int, default=None, help='Number of samples for evaluation (default: all images)')
    parser.add_argument('--num_visualizations', type=int, default=20, help='Number of sample visualizations to save (default: 20)')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size for evaluation (default: 8)')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    
    args = parser.parse_args()
    
    # Create inpainter
    inpainter = Inpainter(args.checkpoint, args.device)
    
    if args.evaluate:
        # Evaluate on test set (all images by default)
        test_dir = args.image_dir
        num_samples = args.num_samples if args.num_samples else None
        print(f"Evaluating on {test_dir} ({'all images' if num_samples is None else f'{num_samples} samples'})..."), args.batch_size
        evaluate_on_dataset(args.checkpoint, test_dir, num_samples, args.device, args.num_visualizations, args.output_dir)
    
    elif args.image:
        # Single image
        print(f"Inpainting {args.image}...")
        result, gt, masked, output, mask = inpainter.inpaint(args.image, args.mask)
        
        # Save result
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        result_path = output_dir / "result.png"
        result.save(result_path)
        print(f"Result saved to {result_path}")
        
        # Save visualization
        viz_path = output_dir / "visualization.png"
        visualize_results(gt, masked, output, mask, save_path=viz_path)
        print(f"Visualization saved to {viz_path}")
    
    elif args.image_dir:
        # Batch processing
        print(f"Processing images in {args.image_dir}...")
        inpainter.inpaint_batch(args.image_dir, args.output_dir, args.mask_dir)
        print(f"Results saved to {args.output_dir}")
    
    else:
        print("Please provide --image or --image_dir")


if __name__ == "__main__":
    main()
