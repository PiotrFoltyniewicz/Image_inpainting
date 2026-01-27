# ARAC-Inpaint

Image inpainting model combining attention mechanisms, adversarial training, and contrastive learning.

## Quick Start

### Setup
```bash
# Install dependencies
pip install -r requirements.txt

# Setup project directories
python main.py setup
```

### Training
```bash
# Train model
python main.py train --train_dir ./data/train

# Train with custom config
python train.py --config config.json
```

Or with docker
```docker
docker-compose up
```

Training metrics can be see on TensorBoard

### Inference
```bash
# Single image
python main.py infer --checkpoint ./checkpoints/best_model.pth --image test.jpg

# Batch inference
python inference.py --checkpoint ./checkpoints/best_model.pth --image_dir ./data/test
```

Or with docker
```docker
docker-compose --profile inference up arac-inference`
```

### Testing & Analysis
```bash
# Analyze intrinsic dimensions
python analyze_id.py --checkpoint ./checkpoints/best_model.pth
```

## Project Structure

- `model.py` - ARAC-Inpaint architecture
- `train.py` - Training script
- `inference.py` - Inference and evaluation
- `dataset.py` - Data loading and preprocessing
- `config.json` - Model and training configuration
- `checkpoints/` - Saved models
- `data/` - Training/validation/test datasets

## Features

- Multi-scale attention mechanisms
- GAN-based adversarial training  
- Contrastive learning for semantic consistency
- Adaptive hyperparameter tuning
- Distributed training support
- Comprehensive metrics and visualization


## Dataset Preparation

Place your images in a directory structure like:
```
data/
  train/
    image1.jpg
    image2.jpg
    ...
  val/
    image1.jpg
    image2.jpg
    ...
  test/
    image1.jpg
    image2.jpg
```

Or put all images directly into `./data` and run script `python split_data.py`


### What This Tests

The overfitting test:
- ✅ Verifies model can learn (should achieve near-zero loss)
- ✅ Checks if loss functions are properly implemented
- ✅ Validates that gradients flow correctly
- ✅ Confirms data pipeline works
- ✅ Saves progress visualizations to `./overfit_test_results/`

## Training

### Single GPU Training (Default)
```bash
python train.py --train_dir ./data/train --val_dir ./data/val --epochs 100 --batch_size 8
```

### Multi-GPU Distributed Training

For faster training on multiple GPUs:

```bash
# Test your distributed setup first
python test_distributed.py

# Train on 2 GPUs
python train_distributed.py --gpus 0,1 --config config.json

# Train on 4 GPUs
python train_distributed.py --gpus 0,1,2,3 --config config.json
```

## Inference

### Single Image Inpainting
```bash
python inference.py \
  --checkpoint ./checkpoints/best_model.pth \
  --image path/to/image.jpg \
  --output_dir ./results
```

### Evaluation
```bash
python inference.py \
  --checkpoint ./checkpoints/best_model.pth \
  --image_dir ./data/test \
  --evaluate \
  --num_samples 100
```