import tensorflow as tf
from pathlib import Path


# Proje ana dizini
BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "dataset" / "processed"

# Görüntü boyutu
IMAGE_SIZE = (128, 128)

# Bir seferde işlenecek fotoğraf sayısı
BATCH_SIZE = 32


def load_datasets():
    
    # Eğitim verileri
    train_dataset = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR / "train",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary",
        shuffle=True,
        seed=42
    )
    class_names = train_dataset.class_names
    # Doğrulama verileri
    validation_dataset = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR / "validation",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary",
        shuffle=False
    )

    # Test verileri
    test_dataset = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR / "test",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary",
        shuffle=False
    )

    # Piksel değerlerini 0-1 aralığına dönüştürüyoruz
    normalization_layer = tf.keras.layers.Rescaling(1./255)

    train_dataset = train_dataset.map(
        lambda images, labels: (
            normalization_layer(images), labels
        )
    )

    validation_dataset = validation_dataset.map(
        lambda images, labels: (
            normalization_layer(images), labels
        )
    )

    test_dataset = test_dataset.map(
        lambda images, labels: (
            normalization_layer(images), labels
        )
    )

    # Veri yükleme performansını iyileştiriyoruz
    train_dataset = train_dataset.prefetch(
        tf.data.AUTOTUNE
    )

    validation_dataset = validation_dataset.prefetch(
        tf.data.AUTOTUNE
    )

    test_dataset = test_dataset.prefetch(
        tf.data.AUTOTUNE
    )


    return train_dataset, validation_dataset, test_dataset, class_names
