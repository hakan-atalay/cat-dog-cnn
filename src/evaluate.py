
import tensorflow as tf
from src.data_loader import load_datasets


def evaluate_model():
    # Veri setlerini yükle
    train_dataset, validation_dataset, test_dataset, class_names = load_datasets()

    # Eğitilmiş modeli yükle
    model = tf.keras.models.load_model("models/cat_dog_cnn.keras")

    # Test veri setinde değerlendir
    loss, accuracy = model.evaluate(test_dataset)

    print("\nTest Sonuçları")
    print("Test Loss:", round(loss, 4))
    print("Test Accuracy:", round(accuracy * 100, 2), "%")


if __name__ == "__main__":
    evaluate_model()
