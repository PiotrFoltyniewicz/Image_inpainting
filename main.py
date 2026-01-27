import argparse
import sys


def print_banner():
    print("\n" + "="*70)
    print("                        ARAC-Inpaint")
    print("     Attention-Reinforced Adversarial Contrastive Inpainting")
    print("="*70 + "\n")


def main():
    print_banner()
    
    parser = argparse.ArgumentParser(
        description='ARAC-Inpaint: Original image inpainting with attention, GAN, and contrastive learning',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Setup command
    subparsers.add_parser('setup', help='Run setup and prepare directories')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train the model')
    train_parser.add_argument('--train_dir', type=str, default='./data', help='Training data directory')
    train_parser.add_argument('--val_dir', type=str, help='Validation data directory')
    train_parser.add_argument('--config', type=str, default='./config.json', help='Config JSON file (default: ./config.json)')
    train_parser.add_argument('--epochs', type=int, help='Number of epochs (overrides config)')
    train_parser.add_argument('--batch_size', type=int, help='Batch size (overrides config)')
    train_parser.add_argument('--resume', type=str, help='Resume from checkpoint')
    
    # Inference command
    infer_parser = subparsers.add_parser('infer', help='Run inference on images')
    infer_parser.add_argument('--checkpoint', type=str, required=True, help='Model checkpoint path')
    infer_parser.add_argument('--image', type=str, help='Single image path')
    infer_parser.add_argument('--image_dir', type=str, help='Directory of images')
    infer_parser.add_argument('--mask', type=str, help='Mask path (optional)')
    infer_parser.add_argument('--output_dir', type=str, default='./results', help='Output directory')
    
    # Evaluation command
    eval_parser = subparsers.add_parser('eval', help='Evaluate model on dataset')
    eval_parser.add_argument('--checkpoint', type=str, required=True, help='Model checkpoint path')
    eval_parser.add_argument('--data_dir', type=str, required=True, help='Data directory')
    eval_parser.add_argument('--num_samples', type=int, default=100, help='Number of samples')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        print("\nQuick start:")
        print("  1. python main.py setup")
        print("  2. python main.py demo")
        print("  3. python main.py train --train_dir ./data/train")
        return
    
    # Execute command
    if args.command == 'setup':
        from setup import main as setup_main
        setup_main()
    
    elif args.command == 'train':
        from train import main as train_main
        sys.argv = ['train.py', '--train_dir', args.train_dir]
        if args.val_dir:
            sys.argv.extend(['--val_dir', args.val_dir])
        if args.config:
            sys.argv.extend(['--config', args.config])
        if args.epochs is not None:
            sys.argv.extend(['--epochs', str(args.epochs)])
        if args.batch_size is not None:
            sys.argv.extend(['--batch_size', str(args.batch_size)])
        if args.resume:
            sys.argv.extend(['--resume', args.resume])
        train_main()
    
    elif args.command == 'infer':
        from inference import main as infer_main
        sys.argv = ['inference.py', '--checkpoint', args.checkpoint]
        if args.image:
            sys.argv.extend(['--image', args.image])
        if args.image_dir:
            sys.argv.extend(['--image_dir', args.image_dir])
        if args.mask:
            sys.argv.extend(['--mask', args.mask])
        sys.argv.extend(['--output_dir', args.output_dir])
        infer_main()
    
    elif args.command == 'eval':
        from inference import evaluate_on_dataset
        evaluate_on_dataset(args.checkpoint, args.data_dir, args.num_samples)
    
    print("\n" + "="*70)
    print("Done!")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()