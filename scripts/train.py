import argparse
from src.training import train_model
from src.utils import resolve

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["brand", "defect"])
    parser.add_argument("--dataset")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-augmentation", action="store_true")
    parser.add_argument("--allow-partial-labels", action="store_true", help="Explicitly acknowledge exploratory training on incomplete annotations")
    args = parser.parse_args()
    dataset = args.dataset or f"datasets/prepared_v1/{'classification' if args.task == 'brand' else 'detection'}"
    print(train_model(args.task, resolve(dataset), epochs=args.epochs, device=args.device, augmentation=not args.no_augmentation, allow_partial=args.allow_partial_labels))

if __name__ == "__main__":
    main()
