
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import tensorflow as tf
import numpy as np

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "cat_dog_cnn.keras"

IMAGE_SIZE = (128, 128)
CLASS_NAMES = ["Cat", "Dog"]

# Modeli bir kez yükle
model = tf.keras.models.load_model(MODEL_PATH)


def predict_image(image_path):
    image = tf.keras.utils.load_img(
        image_path,
        target_size=IMAGE_SIZE
    )

    image_array = tf.keras.utils.img_to_array(image)
    image_array = np.expand_dims(image_array, axis=0)
    image_array = image_array / 255.0

    prediction = model.predict(image_array, verbose=0)[0][0]

    class_index = 1 if prediction >= 0.5 else 0
    confidence = prediction if class_index == 1 else 1 - prediction

    return CLASS_NAMES[class_index], float(confidence) * 100


def select_image():
    file_path = filedialog.askopenfilename(
        title="Bir kedi veya köpek fotoğrafı seç",
        filetypes=[
            ("Görsel dosyaları", "*.jpg *.jpeg *.png *.bmp"),
            ("Tüm dosyalar", "*.*")
        ]
    )

    if not file_path:
        return

    try:
        image = Image.open(file_path)
        image.thumbnail((320, 240))

        photo = ImageTk.PhotoImage(image)

        image_label.config(image=photo)
        image_label.image = photo

        predicted_class, confidence = predict_image(file_path)

        result_label.config(
            text=(
                f"Tahmin: {predicted_class}\n"
                f"Güven skoru: %{confidence:.2f}"
            )
        )

    except Exception as error:
        messagebox.showerror("Hata", str(error))


# Ana pencere
window = tk.Tk()
window.title("Cat & Dog CNN Classifier")
window.geometry("650x650")
window.minsize(450, 400)
window.configure(bg="#f0f2f5")

# Kaydırılabilir ana alan
main_frame = tk.Frame(window, bg="#f0f2f5")
main_frame.pack(fill="both", expand=True)

canvas = tk.Canvas(
    main_frame,
    bg="#f0f2f5",
    highlightthickness=0
)

scrollbar = tk.Scrollbar(
    main_frame,
    orient="vertical",
    command=canvas.yview
)

scrollable_frame = tk.Frame(canvas, bg="#f0f2f5")

scrollable_frame.bind(
    "<Configure>",
    lambda event: canvas.configure(
        scrollregion=canvas.bbox("all")
    )
)

canvas_window = canvas.create_window(
    (0, 0),
    window=scrollable_frame,
    anchor="nw"
)

canvas.configure(yscrollcommand=scrollbar.set)

canvas.pack(side="left", fill="both", expand=True)
scrollbar.pack(side="right", fill="y")


def resize_frame(event):
    canvas.itemconfig(canvas_window, width=event.width)


canvas.bind("<Configure>", resize_frame)


# Fare tekerleği ile kaydırma
def mouse_wheel(event):
    canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")


canvas.bind_all("<MouseWheel>", mouse_wheel)


# Başlık
title_label = tk.Label(
    scrollable_frame,
    text="Kedi - Köpek Görüntü Sınıflandırma",
    font=("Arial", 17, "bold"),
    bg="#f0f2f5",
    fg="#202124"
)
title_label.pack(pady=(20, 8))

# Açıklama
description_label = tk.Label(
    scrollable_frame,
    text="Bilgisayarından bir fotoğraf seç ve tahmini gör.",
    font=("Arial", 10),
    bg="#f0f2f5",
    fg="#555555"
)
description_label.pack(pady=5)

# Fotoğraf seçme butonu
select_button = tk.Button(
    scrollable_frame,
    text="Fotoğraf Seç",
    font=("Arial", 11, "bold"),
    command=select_image,
    bg="#2563eb",
    fg="white",
    activebackground="#1d4ed8",
    activeforeground="white",
    padx=20,
    pady=8,
    cursor="hand2"
)
select_button.pack(pady=15)

# Fotoğraf alanı
image_label = tk.Label(
    scrollable_frame,
    bg="white"
)
image_label.pack(pady=10)

# Tahmin sonucu
result_label = tk.Label(
    scrollable_frame,
    text="Henüz fotoğraf seçilmedi.",
    font=("Arial", 13, "bold"),
    bg="#f0f2f5",
    fg="#202124",
    justify="center"
)
result_label.pack(pady=25)

# Alt bilgi
footer_label = tk.Label(
    scrollable_frame,
    text="Custom CNN Model | Cat & Dog Classification",
    font=("Arial", 9),
    bg="#f0f2f5",
    fg="#777777"
)
footer_label.pack(pady=15)

window.mainloop()
