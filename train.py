import os
import time
import json
import torch

from torch import nn


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()

    # Фиксируем статистики замороженных BatchNorm
    for layer in model.modules():
        if isinstance(layer, nn.BatchNorm2d):
            if not layer.weight.requires_grad:
                layer.eval()

    total_loss = 0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        predictions = outputs.argmax(dim=1)

        total_loss += loss.item() * labels.size(0)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


def validate(model, loader, criterion, device):
    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            predictions = outputs.argmax(dim=1)

            total_loss += loss.item() * labels.size(0)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


def train_model(
    model,
    train_loader,
    val_loader,
    device,
    model_name,
    classes,
    epochs=20,
    learning_rate=0.001
):
    os.makedirs("models", exist_ok=True)
    os.makedirs("output", exist_ok=True)

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    parameters = [
        param for param in model.parameters()
        if param.requires_grad
    ]

    optimizer = torch.optim.Adam(
        parameters,
        lr=learning_rate
    )

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": []
    }

    best_accuracy = -1
    best_epoch = 0

    start_time = time.perf_counter()

    for epoch in range(epochs):
        epoch_start = time.perf_counter()

        train_loss, train_accuracy = train_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        val_loss, val_accuracy = validate(
            model,
            val_loader,
            criterion,
            device
        )

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)

        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_epoch = epoch + 1

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": classes
                },
                f"models/{model_name}.pth"
            )

        epoch_time = time.perf_counter() - epoch_start

        print(
            f"Эпоха {epoch + 1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Accuracy: {train_accuracy:.2%} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {val_accuracy:.2%} | "
            f"Время: {epoch_time:.1f} сек.",
            flush=True
        )

    training_time = time.perf_counter() - start_time

    history["model"] = model_name
    history["epochs"] = epochs
    history["learning_rate"] = learning_rate
    history["batch_size"] = train_loader.batch_size
    history["best_epoch"] = best_epoch
    history["best_val_accuracy"] = best_accuracy
    history["training_time"] = training_time

    with open(
        f"output/{model_name}_history.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            history,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nОбучение завершено")
    print("Лучшая эпоха:", best_epoch)
    print(f"Лучшая Val Accuracy: {best_accuracy:.2%}")
    print(f"Время обучения: {training_time:.2f} сек.")

    return history