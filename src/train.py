
from src.data_loader import load_datasets
from src.model import create_model

EPOCHS = 10


def train_model():
    # Veri setlerini yükle
    train_dataset, validation_dataset, test_dataset, class_names = load_datasets()

    print("Sınıflar:", class_names)

    # CNN modelini oluştur
    model = create_model()

    # Modeli eğit
    history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=EPOCHS
    )

    # Eğitilmiş modeli kaydet
    model.save("models/cat_dog_cnn.keras")

    print("\nModel eğitimi tamamlandı!")
    return model, history


if __name__ == "__main__":
    train_model()
