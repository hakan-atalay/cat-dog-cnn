
from pathlib import Path
import random
import shutil

from PIL import Image, UnidentifiedImageError


# Proje ana dizinini belirliyoruz
BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "dataset" / "raw"
OUTPUT_DIR = BASE_DIR / "dataset" / "processed"

CLASSES = ["Cat", "Dog"]

# Veri dağılımı
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

# Her çalıştırmada aynı dağılımı elde etmek için
RANDOM_SEED = 42



def is_valid_image(image_path):
    try:
        with Image.open(image_path) as img:
            img.load()
            return True
    except (UnidentifiedImageError, OSError, ValueError):
        return False



def split_dataset():
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
        random.seed(RANDOM_SEED)

    for split in ["train", "validation", "test"]:
        for class_name in CLASSES:
            (OUTPUT_DIR / split / class_name).mkdir(
                parents=True,
                exist_ok=True
            )

    for class_name in CLASSES:

        source_dir = RAW_DIR / class_name

        image_paths = list(source_dir.glob("*"))

        valid_images = []
        invalid_count = 0

        # Bozuk fotoğrafları ayıklıyoruz
        for image_path in image_paths:

            if not image_path.is_file():
                continue

            if not is_valid_image(image_path):
                invalid_count += 1
                continue

            valid_images.append(image_path)

        # Fotoğrafları karıştırıyoruz
        random.shuffle(valid_images)

        total = len(valid_images)

        train_end = int(total * TRAIN_RATIO)
        validation_end = train_end + int(
            total * VALIDATION_RATIO
        )

        train_images = valid_images[:train_end]

        validation_images = valid_images[
            train_end:validation_end
        ]

        test_images = valid_images[validation_end:]

        datasets = {
            "train": train_images,
            "validation": validation_images,
            "test": test_images
        }

        # Fotoğrafları ilgili klasörlere kopyalıyoruz
        for split_name, images in datasets.items():

            destination = OUTPUT_DIR / split_name / class_name

            for image_path in images:
                try:
                    with Image.open(image_path) as img:
                        clean_image = img.convert("RGB")

                        clean_image.save(
                            destination / f"{image_path.stem}.jpg",
                            format="JPEG",
                            quality=95
                        )
                except (UnidentifiedImageError, OSError, ValueError):
                    print("Bozuk görüntü atlandı:", image_path)

        print(f"\n{class_name} sonuçları:")
        print(f"Train: {len(train_images)}")
        print(f"Validation: {len(validation_images)}")
        print(f"Test: {len(test_images)}")
        print(f"Bozuk fotoğraf: {invalid_count}")

    print("\nVeri seti hazırlama tamamlandı!")


if __name__ == "__main__":
    split_dataset()
