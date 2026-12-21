
from src.model import create_model

def test_model():
    model = create_model()

    print("\nCNN Model Özeti:")
    model.summary()

    print("\nModel başarıyla oluşturuldu!")


if __name__ == "__main__":
    test_model()
