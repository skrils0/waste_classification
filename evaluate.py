import os
import json
from pathlib import Path
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

from data_loader import create_loaders
from cnn import CNN
from torchvision.models import resnet18
from torch import nn


def load_model(model_name, device, models_dir="models"):
    checkpoint = torch.load(
        Path(models_dir) / f"{model_name}.pth",
        map_location="cpu",
        weights_only=True
    )

    classes = checkpoint["classes"]

    if model_name.startswith("cnn"):
        model = CNN(len(classes))
    else:
        model = resnet18(weights=None)
        model.fc = nn.Linear(
            model.fc.in_features,
            len(classes)
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)
    model.eval()

    return model, classes


def evaluate_model(model, loader, device, classes):
    true_labels = []
    predicted_labels = []

    model.eval()

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            true_labels.extend(labels.tolist())

            predicted_labels.extend(
                predictions.cpu().tolist()
            )

    class_indices = list(range(len(classes)))

    accuracy = accuracy_score(
        true_labels, predicted_labels
    )

    precision = precision_score(
        true_labels,
        predicted_labels,
        labels=class_indices,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        true_labels,
        predicted_labels,
        labels=class_indices,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        true_labels,
        predicted_labels,
        labels=class_indices,
        average="macro",
        zero_division=0
    )

    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=class_indices
    )

    report = classification_report(
        true_labels,
        predicted_labels,
        labels=class_indices,
        target_names=classes,
        zero_division=0
    )

    print("\nРезультаты тестирования:")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

    print("\nМетрики по классам:")
    print(report)

    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1)
    }

    return metrics, matrix


def plot_confusion_matrix(matrix, classes, model_name):
    plt.figure(figsize=(9, 7))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes
    )

    plt.title(f"Матрица ошибок: {model_name}")
    plt.xlabel("Предсказанный класс")
    plt.ylabel("Реальный класс")

    plt.tight_layout()

    plt.savefig(
        f"output/{model_name}_confusion_matrix.png",
        dpi=200
    )

    plt.close()


def plot_history(history, model_name):
    epochs = range(
        1, len(history["train_loss"]) + 1
    )

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)

    plt.plot(
        epochs,
        history["train_loss"],
        label="Train"
    )

    plt.plot(
        epochs,
        history["val_loss"],
        label="Validation"
    )

    plt.title("Функция потерь")
    plt.xlabel("Эпоха")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid()

    plt.subplot(1, 2, 2)

    plt.plot(
        epochs,
        history["train_accuracy"],
        label="Train"
    )

    plt.plot(
        epochs,
        history["val_accuracy"],
        label="Validation"
    )

    plt.title("Точность классификации")
    plt.xlabel("Эпоха")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid()

    plt.suptitle(model_name)

    plt.tight_layout()

    plt.savefig(
        f"output/{model_name}_learning.png",
        dpi=200
    )

    plt.close()


def plot_comparison(results):
    names = list(results.keys())

    metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1_score"
    ]

    plt.figure(figsize=(12, 8))

    for i in range(len(metrics)):
        metric = metrics[i]

        values = [
            results[name][metric]
            for name in names
        ]

        plt.subplot(2, 2, i + 1)

        plt.bar(names, values)

        plt.title(metric)
        plt.ylim(0, 1.1)

        plt.xticks(rotation=15)

        for j in range(len(values)):
            plt.text(
                j,
                values[j] + 0.02,
                f"{values[j]:.3f}",
                ha="center"
            )

    plt.tight_layout()
    plt.savefig("output/comparison.png", dpi=200)
    plt.close()


def plot_training_time(results):
    names = list(results.keys())

    times = [
        results[name]["training_time"]
        for name in names
    ]

    plt.figure(figsize=(9, 5))

    plt.bar(names, times)

    plt.title("Сравнение времени обучения")
    plt.ylabel("Время, сек.")

    plt.xticks(rotation=15)

    plt.tight_layout()
    plt.savefig("output/training_time.png", dpi=200)
    plt.close()


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")

    elif torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def main():
    os.makedirs("output", exist_ok=True)

    device = get_device()

    print("Устройство:", device)

    train_loader, val_loader, test_loader, classes = (
        create_loaders(
            "dataset/dataset-resized",
            batch_size=32,
            augmentation=False
        )
    )

    model_names = [
        "cnn_aug",
        "resnet_aug",
        "cnn_no_aug",
        "resnet_no_aug"
    ]

    results = {}

    for model_name in model_names:
        weights_path = f"models/{model_name}.pth"

        history_path = (
            f"output/{model_name}_history.json"
        )

        if not os.path.exists(weights_path):
            print(f"\nМодель {model_name} не найдена")
            continue

        if not os.path.exists(history_path):
            print(f"\nИстория {model_name} не найдена")
            continue

        print("\n" + "=" * 50)
        print("Модель:", model_name)
        print("=" * 50)

        model, saved_classes = load_model(
            model_name, device
        )

        if saved_classes != classes:
            raise ValueError(
                "Порядок классов не совпадает"
            )

        metrics, matrix = evaluate_model(
            model,
            test_loader,
            device,
            classes
        )

        plot_confusion_matrix(
            matrix,
            classes,
            model_name
        )

        with open(
            history_path,
            "r",
            encoding="utf-8"
        ) as file:
            history = json.load(file)

        plot_history(history, model_name)

        metrics["training_time"] = (
            history["training_time"]
        )

        metrics["best_epoch"] = history["best_epoch"]
        metrics["epochs"] = history["epochs"]

        metrics["learning_rate"] = (
            history["learning_rate"]
        )

        metrics["batch_size"] = history["batch_size"]

        metrics["augmentation"] = (
            not model_name.endswith("no_aug")
        )

        metrics["confusion_matrix"] = matrix.tolist()

        metrics["classes"] = classes

        results[model_name] = metrics

        del model

    if not results:
        print("Нет обученных моделей.")
        return

    plot_comparison(results)
    plot_training_time(results)

    with open(
        "output/results.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nСравнение моделей:")

    print(
        f"{'Model':<18}"
        f"{'Accuracy':>10}"
        f"{'Precision':>12}"
        f"{'Recall':>10}"
        f"{'F1':>10}"
        f"{'Time':>12}"
    )

    for name, result in results.items():
        print(
            f"{name:<18}"
            f"{result['accuracy']:>10.4f}"
            f"{result['precision']:>12.4f}"
            f"{result['recall']:>10.4f}"
            f"{result['f1_score']:>10.4f}"
            f"{result['training_time']:>12.2f}"
        )

    print("\nРезультаты сохранены в output/")


if __name__ == "__main__":
    main()