import os
import shutil
import random
from pathlib import Path


def split_dataset(data_dir='./data', train_ratio=0.4, val_ratio=0.1, seed=42):
    data_path = Path(data_dir)
    
    # Check if train/val/test directories already exist
    train_dir = data_path / 'train'
    val_dir = data_path / 'val'
    test_dir = data_path / 'test'
    
    if train_dir.exists() or val_dir.exists() or test_dir.exists():
        response = input(f"train/val/test directories already exist in {data_dir}. Delete and recreate? (yes/no): ")
        if response.lower() != 'yes':
            print("Aborted.")
            return
        if train_dir.exists():
            shutil.rmtree(train_dir)
        if val_dir.exists():
            shutil.rmtree(val_dir)
        if test_dir.exists():
            shutil.rmtree(test_dir)
    
    # Collect all image files in the root data directory (not subdirectories)
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.JPEG', '.JPG', '.PNG', '.BMP', '.WEBP'}
    image_files = []
    
    for file in data_path.iterdir():
        if file.is_file() and file.suffix in valid_extensions:
            image_files.append(file)
    
    if len(image_files) == 0:
        print(f"No images found in {data_dir}")
        return
    
    print(f"Found {len(image_files)} images in {data_dir}")
    
    # Shuffle images with fixed seed for reproducibility
    random.seed(seed)
    random.shuffle(image_files)
    
    # Split into train, val, and test
    train_split_idx = int(len(image_files) * train_ratio)
    val_split_idx = int(len(image_files) * (train_ratio + val_ratio))
    
    train_files = image_files[:train_split_idx]
    val_files = image_files[train_split_idx:val_split_idx]
    test_files = image_files[val_split_idx:]
    
    print(f"\nSplitting:")
    print(f"  Train: {len(train_files)} images ({len(train_files)/len(image_files)*100:.1f}%)")
    print(f"  Val:   {len(val_files)} images ({len(val_files)/len(image_files)*100:.1f}%)")
    print(f"  Test:  {len(test_files)} images ({len(test_files)/len(image_files)*100:.1f}%)")
    
    # Create directories
    train_dir.mkdir(exist_ok=True)
    val_dir.mkdir(exist_ok=True)
    test_dir.mkdir(exist_ok=True)
    
    # Move files
    print("\nMoving files...")
    for i, file in enumerate(train_files):
        shutil.move(str(file), str(train_dir / file.name))
        if (i + 1) % 1000 == 0:
            print(f"  Moved {i + 1}/{len(train_files)} training images...")
    
    for i, file in enumerate(val_files):
        shutil.move(str(file), str(val_dir / file.name))
        if (i + 1) % 100 == 0:
            print(f"  Moved {i + 1}/{len(val_files)} validation images...")
    
    for i, file in enumerate(test_files):
        shutil.move(str(file), str(test_dir / file.name))
        if (i + 1) % 1000 == 0:
            print(f"  Moved {i + 1}/{len(test_files)} test images...")
    
    print("\n Done!")
    print(f"  Training images:   {train_dir}")
    print(f"  Validation images: {val_dir}")
    print(f"  Test images:       {test_dir}")


if __name__ == '__main__':
    split_dataset()
