import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchvision import transforms
from PIL import Image
import numpy as np
import os
import random
from pathlib import Path


class RandomMaskGenerator:
    def __init__(self, img_size=256):
        self.img_size = img_size
        
    def generate_random_bbox_mask(self, max_bbox_size=64, max_bbox_delta=20):
        mask = np.ones((self.img_size, self.img_size), dtype=np.float32)
        
        # Random number of boxes (1-3) - reduced from 1-4
        num_boxes = random.randint(1, 3)
        
        for _ in range(num_boxes):
            box_size = random.randint(max_bbox_size // 2, max_bbox_size)
            x = random.randint(0, self.img_size - box_size)
            y = random.randint(0, self.img_size - box_size)
            
            # Add some randomness to box shape
            w = box_size + random.randint(-max_bbox_delta, max_bbox_delta)
            h = box_size + random.randint(-max_bbox_delta, max_bbox_delta)
            
            w = min(max(w, 20), self.img_size - x)
            h = min(max(h, 20), self.img_size - y)
            
            mask[y:y+h, x:x+w] = 0
            
        return mask
    
    def generate_irregular_mask(self, max_angle=4, max_len=30, max_width=20, num_strokes=3):
        mask = np.ones((self.img_size, self.img_size), dtype=np.float32)
        
        for _ in range(num_strokes):
            # Random starting point
            x = random.randint(0, self.img_size)
            y = random.randint(0, self.img_size)
            
            # Random angle
            angle = random.uniform(0, 2 * np.pi)
            
            # Number of vertices
            num_vertices = random.randint(4, 12)
            
            for v in range(num_vertices):
                # Random length and angle change
                length = random.randint(10, max_len)
                angle_change = random.uniform(-max_angle, max_angle)
                angle += angle_change
                
                # Calculate end point
                x_end = int(x + length * np.cos(angle))
                y_end = int(y + length * np.sin(angle))
                
                # Clip to image boundaries
                x_end = max(0, min(x_end, self.img_size - 1))
                y_end = max(0, min(y_end, self.img_size - 1))
                
                # Draw line with random width
                width = random.randint(10, max_width)
                self._draw_thick_line(mask, (x, y), (x_end, y_end), width)
                
                x, y = x_end, y_end
                
        return mask
    
    def _draw_thick_line(self, mask, start, end, thickness):
        x1, y1 = start
        x2, y2 = end
        
        # Bresenham's line algorithm with thickness
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        sx = 1 if x1 < x2 else -1
        sy = 1 if y1 < y2 else -1
        err = dx - dy
        
        points = []
        while True:
            points.append((x1, y1))
            
            if x1 == x2 and y1 == y2:
                break
                
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x1 += sx
            if e2 < dx:
                err += dx
                y1 += sy
        
        # Draw thick line
        for x, y in points:
            for dx in range(-thickness//2, thickness//2):
                for dy in range(-thickness//2, thickness//2):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < self.img_size and 0 <= ny < self.img_size:
                        mask[ny, nx] = 0
    
    def generate_mixed_mask(self):
        if random.random() < 0.5:
            return self.generate_random_bbox_mask()
        else:
            return self.generate_irregular_mask()


class InpaintingDataset(Dataset):
    def __init__(self, image_dir, img_size=256, mode='train'):
        self.image_dir = Path(image_dir)
        self.img_size = img_size
        self.mode = mode
        
        # Collect all image files
        image_paths_set = set()  # Use set to avoid duplicates
        valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        
        for ext in valid_extensions:
            image_paths_set.update(self.image_dir.rglob(f'*{ext}'))
            image_paths_set.update(self.image_dir.rglob(f'*{ext.upper()}'))
        
        self.image_paths = list(image_paths_set)
        
        if len(self.image_paths) == 0:
            raise ValueError(f"No images found in {image_dir}")
        
        print(f"Found {len(self.image_paths)} images in {image_dir}")
        
        # Transformations
        if mode == 'train':
            self.transform = transforms.Compose([
                transforms.Resize((img_size + 30, img_size + 30)),
                transforms.RandomCrop(img_size),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            ])
        
        self.mask_generator = RandomMaskGenerator(img_size)
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Load image
        img_path = self.image_paths[idx]
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            # Return a random other image
            return self.__getitem__(random.randint(0, len(self) - 1))
        
        # Apply transformations
        image = self.transform(image)
        
        # Generate mask
        mask = self.mask_generator.generate_mixed_mask()
        mask_tensor = torch.from_numpy(mask).unsqueeze(0).float()
        
        # Create masked image
        masked_image = image * mask_tensor
        
        return {
            'image': image,  # Ground truth
            'masked_image': masked_image,  # Input to generator
            'mask': mask_tensor  # 1 = known region, 0 = missing region
        }


def create_dataloaders(train_dir, val_dir=None, test_dir=None, batch_size=8, img_size=256, num_workers=4, 
                       distributed=False, rank=0, world_size=1):
    """
    Create train, validation, and test dataloaders
    
    Args:
        train_dir: Directory with training images
        val_dir: Directory with validation images (optional)
        test_dir: Directory with test images (optional)
        batch_size: Batch size per GPU
        img_size: Image size
        num_workers: Number of data loading workers
        distributed: Whether to use distributed training
        rank: Process rank for distributed training
        world_size: Number of processes for distributed training
    
    Returns:
        train_loader, val_loader, test_loader (val_loader and test_loader can be None)
    """
    train_dataset = InpaintingDataset(train_dir, img_size=img_size, mode='train')
    
    # Create sampler for distributed training
    train_sampler = None
    if distributed:
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            drop_last=True
        )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=(train_sampler is None),  # Don't shuffle if using distributed sampler
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = None
    if val_dir and os.path.exists(val_dir):
        val_dataset = InpaintingDataset(val_dir, img_size=img_size, mode='val')
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
    
    test_loader = None
    if test_dir and os.path.exists(test_dir):
        test_dataset = InpaintingDataset(test_dir, img_size=img_size, mode='val')
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
    
    return train_loader, val_loader, test_loader
