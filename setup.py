import os
from pathlib import Path


def prepare_directories():
    dirs = ['checkpoints', 'samples', 'results']
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
        print(f" Created directory: {d}")
    
    # Check if data directory exists
    if Path('data').exists():
        print(f" Data directory found")
    else:
        Path('data').mkdir(parents=True, exist_ok=True)
        print(f" Created data directory")


def check_dataset():
    data_path = Path('data')
    
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    all_images = []
    
    for ext in image_extensions:
        all_images.extend(list(data_path.rglob(f'*{ext}')))
        all_images.extend(list(data_path.rglob(f'*{ext.upper()}')))
    
    num_images = len(all_images)
    
    if num_images > 0:
        print(f"\n Found {num_images} images in ./data/")
        
        # Count images in subdirectories
        train_images = len(list(Path('data/train').rglob('*.*'))) if Path('data/train').exists() else 0
        val_images = len(list(Path('data/val').rglob('*.*'))) if Path('data/val').exists() else 0
        
        if train_images > 0:
            print(f"  - Training images: {train_images}")
        if val_images > 0:
            print(f"  - Validation images: {val_images}")
            
        return True
    else:
        print("\n No images found in ./data/")
        print("  Please place images in ./data/ or ./data/train/")
        return False


def check_requirements():
    print("\nChecking requirements...")
    
    required_packages = [
        'torch', 'torchvision', 'PIL', 'numpy', 
        'matplotlib', 'tqdm', 'kagglehub'
    ]
    
    missing = []
    for package in required_packages:
        try:
            __import__(package)
            print(f" {package}")
        except ImportError:
            print(f" {package}")
            missing.append(package)
    
    if missing:
        print("\nMissing packages. Install with:")
        print("pip install torch torchvision pillow numpy matplotlib tqdm kagglehub")
        return False
    
    return True


def print_next_steps(num_images=0):
    print("\n" + "="*60)
    print("SETUP COMPLETE!")
    print("="*60)
    
    if num_images > 0:
        print(f"\n Ready to train with {num_images} images!")
    

def main():
    print("="*60)
    print("ARAC-Inpaint Setup")
    print("Attention-Reinforced Adversarial Contrastive Inpainting")
    print("="*60)
    
    # Check requirements
    if not check_requirements():
        print("\nPlease install requirements first:")
        print("pip install -r requirements.txt")
        return
    
    # Prepare directories
    print("\nPreparing directories...")
    prepare_directories()
    
    # Check for existing dataset
    print("\nChecking for dataset...")
    has_data = check_dataset()
    
    if has_data:
        # Count images
        data_path = Path('data')
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        all_images = []
        for ext in image_extensions:
            all_images.extend(list(data_path.rglob(f'*{ext}')))
            all_images.extend(list(data_path.rglob(f'*{ext.upper()}')))
        
        print_next_steps(len(all_images))
    else:
        print("\n Please add images to ./data/ directory before training")
        print_next_steps(0)


if __name__ == "__main__":
    main()
