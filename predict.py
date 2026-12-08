import os
import argparse
import torch
import matplotlib.pyplot as plt

from PIL import Image
from data_loader import get_transforms
from evaluate import load_model, get_device


CLASS_NAMES = {
    "cardboard": "Картон",
    "glass": "Стекло",
    "metal": "Металл",
    "paper": "Бумага",
    "plastic": "Пластик",
    "trash": "Прочие отходы"
}


def predict_image(model, image, device, classes):
    _, transform = get_transforms(
        augmentation=False
    )

    image_tensor = transform(image)

    image_tensor = image_tensor.unsqueeze(0)

    image_tensor = image_tensor.to(device)

    model.eval()

    with torch.no_grad():
        outputs = model(image_tensor)

        probabilities = torch.softmax(
            outputs, dim=1
        )

        probabilities = probabilities[0].cpu()

    index = probabilities.argmax().item()

    predicted_class = classes[index]

    confidence = probabilities[index].item()

    return predicted_class, confidence, probabilities


def show_result(
    image,
    predicted_class,
    confidence,
    probabilities,
    classes,
    model_name
):
    os.makedirs("output", exist_ok=True)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)

    plt.imshow(image)

    plt.title(
        f"{CLASS_NAMES[predicted_class]}\n"
        f"Уверенность: {confidence:.2%}"
    )

    plt.axis("off")

    plt.subplot(1, 2, 2)

    names = [
        CLASS_NAMES[name] for name in classes
    ]

    values = [
        value * 100
        for value in probabilities.tolist()
    ]

    plt.barh(names, values)

    plt.xlabel("Вероятность, %")
    plt.title("Результаты классификации")
    plt.xlim(0, 100)

    for i in range(len(values)):
        plt.text(
            min(values[i] + 1, 92),
            i,
            f"{values[i]:.1f}%",
            va="center"
        )

    plt.suptitle(model_name)

    plt.tight_layout()

    plt.savefig(
        f"output/{model_name}_prediction.png",
        dpi=200
    )

    plt.show()
    plt.close()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        required=True
    )

    parser.add_argument(
        "--model",
        choices=[
            "cnn_aug",
            "cnn_no_aug",
            "resnet_aug",
            "resnet_no_aug"
        ],
        default="resnet_no_aug"
    )

    args = parser.parse_args()

    if not os.path.isfile(args.image):
        print("Изображение не найдено.")
        return

    weights_path = f"models/{args.model}.pth"

    if not os.path.isfile(weights_path):
        print("Сохранённая модель не найдена.")
        return

    device = get_device()

    print("Устройство:", device)
    print("Модель:", args.model)

    try:
        with Image.open(args.image) as source:
            image = source.convert("RGB")

    except (OSError, ValueError):
        print("Не удалось открыть изображение.")
        return

    model, classes = load_model(
        args.model, device
    )

    predicted_class, confidence, probabilities = (
        predict_image(
            model,
            image,
            device,
            classes
        )
    )

    print("\nРезультат классификации:")

    print(
        "Предсказанный класс:",
        CLASS_NAMES[predicted_class]
    )

    print(f"Уверенность: {confidence:.2%}")

    print("\nВероятности по классам:")

    for i in range(len(classes)):
        print(
            f"{CLASS_NAMES[classes[i]]:<18}"
            f"{probabilities[i].item():.2%}"
        )

    show_result(
        image,
        predicted_class,
        confidence,
        probabilities,
        classes,
        args.model
    )


if __name__ == "__main__":
    main()