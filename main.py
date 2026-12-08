import argparse
import torch

from data_loader import create_loaders
from cnn import CNN
from resnet import create_resnet
from train import train_model


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")

    elif torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="dataset/dataset-resized"
    )

    parser.add_argument(
        "--model",
        choices=["cnn", "resnet", "both"],
        default="both"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=20
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=32
    )

    parser.add_argument(
        "--learning_rate",
        type=float,
        default=None
    )

    parser.add_argument(
        "--no_augmentation",
        action="store_true"
    )

    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Эпохи и размер батча должны быть больше нуля")

    if args.learning_rate is not None:
        if args.learning_rate <= 0:
            parser.error("Скорость обучения должна быть больше нуля")

    device = get_device()

    print("Устройство:", device)

    augmentation = not args.no_augmentation

    suffix = "aug" if augmentation else "no_aug"

    if args.model in ["cnn", "both"]:
        torch.manual_seed(42)

        train_loader, val_loader, test_loader, classes = (
            create_loaders(
                args.input,
                batch_size=args.batch_size,
                augmentation=augmentation
            )
        )

        print("\nОбучение CNN")

        model = CNN(len(classes))

        train_model(
            model,
            train_loader,
            val_loader,
            device,
            f"cnn_{suffix}",
            classes,
            epochs=args.epochs,
            learning_rate=args.learning_rate or 0.001
        )

    if args.model in ["resnet", "both"]:
        torch.manual_seed(42)

        train_loader, val_loader, test_loader, classes = (
            create_loaders(
                args.input,
                batch_size=args.batch_size,
                augmentation=augmentation
            )
        )

        print("\nОбучение ResNet18")

        model = create_resnet(len(classes))

        train_model(
            model,
            train_loader,
            val_loader,
            device,
            f"resnet_{suffix}",
            classes,
            epochs=args.epochs,
            learning_rate=args.learning_rate or 0.0001
        )


if __name__ == "__main__":
    main()