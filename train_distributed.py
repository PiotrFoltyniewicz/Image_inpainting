import os
import sys
import argparse
import subprocess


def main():
    parser = argparse.ArgumentParser(description='Launch distributed training')
    parser.add_argument('--gpus', type=str, default='0', 
                       help='Comma-separated list of GPU IDs (e.g., "0,1,2,3")')
    parser.add_argument('--config', type=str, default='./config.json',
                       help='Path to config file')
    parser.add_argument('--train_dir', type=str, default='./data/train',
                       help='Training data directory')
    parser.add_argument('--val_dir', type=str, default='./data/val',
                       help='Validation data directory')
    parser.add_argument('--epochs', type=int, default=None,
                       help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=None,
                       help='Batch size per GPU')
    parser.add_argument('--img_size', type=int, default=None,
                       help='Image size')
    parser.add_argument('--resume', type=str, default=None,
                       help='Resume from checkpoint')
    parser.add_argument('--master_port', type=str, default='29500',
                       help='Master port for distributed training')
    
    args = parser.parse_args()
    
    # Parse GPU list
    gpu_ids = [int(x.strip()) for x in args.gpus.split(',')]
    num_gpus = len(gpu_ids)
    
    # Set visible GPUs
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpus
    
    if num_gpus == 1:
        # Single GPU training (no distributed)
        print(f"Starting single-GPU training on GPU {gpu_ids[0]}")
        cmd = ['python', 'train.py']
        
        if args.config:
            cmd.extend(['--config', args.config])
        if args.train_dir:
            cmd.extend(['--train_dir', args.train_dir])
        if args.val_dir:
            cmd.extend(['--val_dir', args.val_dir])
        if args.epochs is not None:
            cmd.extend(['--epochs', str(args.epochs)])
        if args.batch_size is not None:
            cmd.extend(['--batch_size', str(args.batch_size)])
        if args.img_size is not None:
            cmd.extend(['--img_size', str(args.img_size)])
        if args.resume:
            cmd.extend(['--resume', args.resume])
        
        subprocess.run(cmd)
    else:
        # Multi-GPU distributed training
        print(f"Starting distributed training on {num_gpus} GPUs: {gpu_ids}")
        
        # Set up environment variables for torch.distributed
        os.environ['MASTER_ADDR'] = 'localhost'
        os.environ['MASTER_PORT'] = args.master_port
        
        # Build command for torch.distributed.launch
        cmd = [
            'python', '-m', 'torch.distributed.launch',
            '--nproc_per_node', str(num_gpus),
            '--master_port', args.master_port,
            'train.py',
            '--distributed'
        ]
        
        if args.config:
            cmd.extend(['--config', args.config])
        if args.train_dir:
            cmd.extend(['--train_dir', args.train_dir])
        if args.val_dir:
            cmd.extend(['--val_dir', args.val_dir])
        if args.epochs is not None:
            cmd.extend(['--epochs', str(args.epochs)])
        if args.batch_size is not None:
            cmd.extend(['--batch_size', str(args.batch_size)])
        if args.img_size is not None:
            cmd.extend(['--img_size', str(args.img_size)])
        if args.resume:
            cmd.extend(['--resume', args.resume])
        
        print(f"Command: {' '.join(cmd)}")
        subprocess.run(cmd)


if __name__ == '__main__':
    main()
