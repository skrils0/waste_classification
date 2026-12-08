import os
import matplotlib.pyplot as plt

from PIL import Image
from torchvision.datasets import ImageFolder
from torchvision import transforms
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split


def load_dataset(path):
    return ImageFolder(path)


def analyze_dataset(dataset):
    counts = [0] * len(dataset.classes)

    for path, label in dataset.samples:
        counts[label] += 1

    print("Всего изображений:", len(dataset))
    print("Количество классов:", len(dataset.classes))
    print("\nРаспределение по классам:")

    for i in range(len(dataset.classes)):
        print(dataset.classes[i], "-", counts[i])

    return counts


def check_images(dataset):
    damaged = []

    for path, label in dataset.samples:
        try:
            with Image.open(path) as image:
                image.load()
        except (OSError, ValueError):
            damaged.append(path)

    print("\nПовреждённых изображений:", len(damaged))

    for path in damaged:
        print(path)

    return damaged


def plot_distribution(dataset, counts):
    os.makedirs("output", exist_ok=True)

    plt.figure(figsize=(9, 5))
    plt.bar(dataset.classes, counts)
    plt.title("Распределение изображений")
    plt.xlabel("Класс отходов")
    plt.ylabel("Количество изображений")
    plt.tight_layout()
    plt.savefig("output/distribution.png")
    plt.show()
    plt.close()


def show_examples(dataset):
    os.makedirs("output", exist_ok=True)
    plt.figure(figsize=(12, 7))
    shown = []

    for path, label in dataset.samples:
        if label not in shown:
            shown.append(label)

            with Image.open(path) as image:
                plt.subplot(2, 3, len(shown))
                plt.imshow(image.convert("RGB"))

            plt.title(dataset.classes[label])
            plt.axis("off")

        if len(shown) == len(dataset.classes):
            break

    plt.tight_layout()
    plt.savefig("output/examples.png")
    plt.show()
    plt.close()


def split_dataset(dataset):
    indices = list(range(len(dataset)))

    train_indices, temp_indices = train_test_split(
        indices,
        test_size=0.30,
        stratify=dataset.targets,
        random_state=42
    )

    temp_labels = [dataset.targets[i] for i in temp_indices]

    val_indices, test_indices = train_test_split(
        temp_indices,
        test_size=0.5,
        stratify=temp_labels,
        random_state=42
    )

    return train_indices, val_indices, test_indices


def get_transforms(augmentation=True):
    train_transforms = [transforms.Resize((224, 224))]

    if augmentation:
        train_transforms.extend([
            transforms.RandomRotation(15),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2)
        ])

    train_transforms.extend([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    test_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    return transforms.Compose(train_transforms), test_transforms


def create_loaders(path, batch_size=32, augmentation=True):
    dataset = load_dataset(path)
    train_indices, val_indices, test_indices = split_dataset(dataset)
    train_transform, test_transform = get_transforms(augmentation)

    train_data = ImageFolder(path, transform=train_transform)
    test_data = ImageFolder(path, transform=test_transform)

    train_dataset = Subset(train_data, train_indices)
    val_dataset = Subset(test_data, val_indices)
    test_dataset = Subset(test_data, test_indices)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size,
        shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size,
        shuffle=False, num_workers=0
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size,
        shuffle=False, num_workers=0
    )

    print("\nРазмеры выборок:")
    print("Train:", len(train_dataset))
    print("Validation:", len(val_dataset))
    print("Test:", len(test_dataset))

    return train_loader, val_loader, test_loader, dataset.classes


def print_split_distribution(train_loader, val_loader, test_loader, classes):
    loaders = [train_loader, val_loader, test_loader]
    results = []

    for loader in loaders:
        counts = [0] * len(classes)

        for index in loader.dataset.indices:
            label = loader.dataset.dataset.targets[index]
            counts[label] += 1

        results.append(counts)

    print("\nРаспределение по выборкам:")
    print(f"{'Class':<12}{'Train':>8}{'Val':>8}{'Test':>8}")

    for i in range(len(classes)):
        print(
            f"{classes[i]:<12}"
            f"{results[0][i]:>8}"
            f"{results[1][i]:>8}"
            f"{results[2][i]:>8}"
        )
