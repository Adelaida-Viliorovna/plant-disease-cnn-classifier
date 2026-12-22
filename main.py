import time
import threading
import tkinter as tk
from PIL import Image, ImageTk
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Sequential
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import sys
import io
import os
import json
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import queue

# Підготовка шляхів до папок даних
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(BASE_DIR, 'train')
VALIDATION_DIR = os.path.join(BASE_DIR, 'validation')
TEST_DIR = os.path.join(BASE_DIR, 'test')
LEAF_1 = os.path.join(BASE_DIR, 'leaf_1.jpg')
LEAF_2 = os.path.join(BASE_DIR, 'leaf_2.jpg')

HISTORY_FILE = os.path.join(BASE_DIR, 'training_history.json')

# Глобальні змінні для моделі та класових назв
model = None
class_names = []

history = None
log_queue = queue.Queue() # Черга для логів

# Клас для перенаправлення stdout у чергу
class RedirectOutput(io.StringIO):
    def __init__(self, log_queue):
        super().__init__()
        self.log_queue = log_queue

    def write(self, message):
        self.log_queue.put(message)

    def flush(self):
        pass

# Оновлення GUI з логів черги
def process_log_queue():
    while not log_queue.empty():
        message = log_queue.get()
        console_text.insert(tk.END, message)
        console_text.see(tk.END)
    root.after(100, process_log_queue)

# Функція аналізу одного зображення
def analyze_image(image_path, model, class_names, result_label, img_label, img_height, img_width):
    img = tf.keras.preprocessing.image.load_img(image_path, target_size=(img_height, img_width))
    img_array = tf.keras.preprocessing.image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)
    predicted_class = class_names[np.argmax(predictions)]
    confidence = 100 * np.max(predictions)

    result_label.config(text=f"Хвороба: {predicted_class} ({confidence:.2f}%)")
    img_display = ImageTk.PhotoImage(Image.open(image_path).resize((200, 200)))
    img_label.config(image=img_display)
    img_label.image = img_display


# Функція для збереження логів у текстовий файл
def save_logs_to_file():
    try:
        logs = console_text.get("1.0", tk.END)  # Отримуємо весь текст із віджета
        with open("training_logs.txt", "w", encoding="utf-8") as file:
            file.write(logs.strip())  # Зберігаємо текст у файл
        print("Логи успішно збережено в файл 'training_logs.txt'.")
    except Exception as e:
        print(f"Помилка при збереженні логів: {e}")

# Функція побудови графіків
def plot_metrics(history_data):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))

    # Точність
    ax1.plot(history_data['accuracy'], label='Тренувальна точність')
    ax1.plot(history_data['val_accuracy'], label='Валідаційна точність')
    ax1.set_title('Графік точності')
    ax1.set_xlabel('Епохи')
    ax1.set_ylabel('Точність')
    ax1.legend()

    # Втрати
    ax2.plot(history_data['loss'], label='Тренувальні втрати')
    ax2.plot(history_data['val_loss'], label='Валідаційні втрати')
    ax2.set_title('Графік втрат')
    ax2.set_xlabel('Епохи')
    ax2.set_ylabel('Втрати')
    ax2.legend()

    return fig

# Функція для побудови графіків у головному потоці
def show_graphs(history_data):
    fig = plot_metrics(history_data)
    canvas = FigureCanvasTkAgg(fig, master=root)
    canvas.draw()
    canvas.get_tk_widget().pack()

# Функція для збереження історії навчання
def save_training_history(history):
    try:
        history_data = {key: [float(value) for value in values] for key, values in history.history.items()}
        with open(HISTORY_FILE, 'w') as f:
            json.dump(history_data, f)
        print("Історія навчання збережена.")
    except Exception as e:
        print(f"Помилка при збереженні історії: {e}")

# Функція для завантаження історії навчання
def load_training_history():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, 'r') as f:
                return json.load(f)
        except json.JSONDecodeError as e:
            print(f"Помилка при завантаженні JSON: {e}")
    else:
        print("Файл історії навчання не знайдений. Навчання відбудеться без графіків.")
    return None

# Основна функція навчання моделі
def train_model():
    global model, class_names, history  # використовуємо глобальні змінні для доступу до моделі та класів
    
    train_button.config(state='disabled') # Вимикаємо кнопку
    try:
        start_time = time.time()

        img_height, img_width = 256, 256
        num_classes, epochs = 4, 10

        print("\nСтворення генераторів даних...")
        train_datagen = ImageDataGenerator(rescale=1. / 255)
        test_datagen = ImageDataGenerator(rescale=1. / 255)

        train_generator = train_datagen.flow_from_directory(TRAIN_DIR, target_size=(img_height, img_width),
                                                             batch_size=32, class_mode='categorical')
        val_generator = test_datagen.flow_from_directory(VALIDATION_DIR, target_size=(img_height, img_width),
                                                         batch_size=32, class_mode='categorical')
        test_generator = test_datagen.flow_from_directory(TEST_DIR, target_size=(img_height, img_width),
                                                          batch_size=32, class_mode='categorical')

        class_names = list(train_generator.class_indices.keys())
        print("\nСтворення моделі нейронної мережі...")

        model = Sequential([
            layers.Conv2D(32, 3, activation='relu', input_shape=(img_height, img_width, 3)),
            layers.MaxPooling2D(),
            layers.Conv2D(64, 3, activation='relu'),
            layers.MaxPooling2D(),
            layers.Conv2D(128, 3, activation='relu'),
            layers.MaxPooling2D(),
            layers.Flatten(),
            layers.Dense(128, activation='relu'),
            layers.Dense(num_classes, activation='softmax')
        ])
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

        # Додавання колбеків
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
            ModelCheckpoint('best_model.h5', monitor='val_loss', save_best_only=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-6)
        ]

        print("\nНавчання моделі...")
        history = model.fit(train_generator, epochs=epochs, validation_data=val_generator, callbacks=callbacks)

        # Збереження моделі
        model.save("plant_disease_model.h5")
        
        # Збереження історії навчання
        save_training_history(history)

        # Тестування моделі
        print("\nОцiнка моделі на тестових даних...")
        test_loss, test_acc = model.evaluate(test_generator)
        print(f"Точність на тестових даних: {test_acc * 100:.2f}%")

        # Час роботи
        end_time = time.time()
        print(f"\nЧас роботи: {end_time - start_time:.2f} секунд")
        print("\nНавчання завершено!")

        # Побудова графіків
        root.after(0, lambda: show_graphs(history.history))
    except Exception as e:
        print(f"Помилка під час навчання: {e}")
    finally:
        train_button.config(state='normal')

# Завантаження вже навченої моделі
def load_trained_model():
    global model, class_names
    if os.path.exists('plant_disease_model.h5'):
        model = tf.keras.models.load_model('plant_disease_model.h5')
        print("Модель завантажена з файлу.")
        # Завантаження класів із файлу
        class_names = os.listdir(TRAIN_DIR)
        history_data = load_training_history()
        if history_data:
            print("Історія навчання завантажена.")
            root.after(0, lambda: show_graphs(history_data))
    else:
        print("Модель не знайдена, починається навчання.")

# Інтерфейс користувача
def start_training():
    console_text.delete(1.0, tk.END)
    thread = threading.Thread(target=train_model)
    thread.start()

# Функція для відображення зображень листків
def display_images():
    leaf_1_img = Image.open(LEAF_1).resize((200, 200))
    leaf_2_img = Image.open(LEAF_2).resize((200, 200))

    leaf_1_display = ImageTk.PhotoImage(leaf_1_img)
    leaf_2_display = ImageTk.PhotoImage(leaf_2_img)

    img_label_1.config(image=leaf_1_display)
    img_label_1.image = leaf_1_display

    img_label_2.config(image=leaf_2_display)
    img_label_2.image = leaf_2_display

# Створення головного вікна
root = tk.Tk()
root.title("Аналіз захворювань рослин")

# Текстовий віджет для виводу
console_text = tk.Text(root, wrap=tk.WORD, height=15, width=80)
console_text.pack()

sys.stdout = RedirectOutput(log_queue)

# Кнопка запуску навчання
train_button = tk.Button(root, text="Почати навчання", command=start_training)
train_button.pack()

image_frame = tk.Frame(root)  # Окремий контейнер для зображень
image_frame.pack()

# Відображення зображень листків
result_label_1 = tk.Label(image_frame, text="Листок 1:")
result_label_1.grid(row=0, column=0, padx=10)

result_label_2 = tk.Label(image_frame, text="Листок 2:")
result_label_2.grid(row=0, column=2, padx=10)

img_label_1 = tk.Label(image_frame)
img_label_1.grid(row=1, column=0, padx=10)

img_label_2 = tk.Label(image_frame)
img_label_2.grid(row=1, column=2, padx=10)

result_1 = tk.Label(image_frame, text="Результат аналізу 1", font=("Arial", 12))
result_1.grid(row=2, column=0, pady=10)

result_2 = tk.Label(image_frame, text="Результат аналізу 2", font=("Arial", 12))
result_2.grid(row=2, column=2, pady=10)

# Кнопка для аналізу обох зображень
button_frame = tk.Frame(root)
button_frame.pack(pady=10)

analyze_button = tk.Button(button_frame, text="Аналізувати листки", 
                           command=lambda: analyze_images(LEAF_1, LEAF_2, model, class_names, result_1, result_2, img_label_1, img_label_2, 256, 256))
analyze_button.grid(row=0, column=0)


# Кнопка для збереження логів
save_button = tk.Button(root, text="Зберегти логи", command=save_logs_to_file)
save_button.pack(pady=10)


# Функція для аналізу обох листків
def analyze_images(leaf_1, leaf_2, model, class_names, result_1, result_2, img_label_1, img_label_2, img_height, img_width):
    if model is None:
        print("Модель не завантажена. Спочатку проведіть навчання.")
        return

    # Аналіз першого листка
    analyze_image(leaf_1, model, class_names, result_1, img_label_1, img_height, img_width)

    # Аналіз другого листка
    analyze_image(leaf_2, model, class_names, result_2, img_label_2, img_height, img_width)

# Завантаження моделі при старті
load_trained_model()

# Відображення зображень листків
display_images()

# Обробка логів у головному потоці
process_log_queue()

root.mainloop()
