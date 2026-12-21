
from src.data_loader import load_datasets

train_dataset, validation_dataset, test_dataset = load_datasets()

# İlk batch'i alıyoruz
images, labels = next(iter(train_dataset))

print("Görüntü boyutu:", images.shape)
print("Etiket boyutu:", labels.shape)

print("Minimum piksel:", images.numpy().min())
print("Maksimum piksel:", images.numpy().max())

print("İlk 10 etiket:")
print(labels.numpy()[:10])
