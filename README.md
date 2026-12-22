# Software implementation of a neural network technology for the recognition and cataloging of plant diseases based on leaf images

**Master's Qualification Work**

**University:** Ukrainian State University of Science and Technologies

**Faculty:** Faculty of Applied Computer Technologies

**Department:** Department of Information Technology and Systems

**Study Program:** Information Control Systems and Technologies (Information technology design)

**Speciality:** 122 - Computer Sciences

**Author:** Anastasiia Lyzohub (Group КН04-23-M)

**Supervisor:** Kateryna Ostrovska, PhD in Technical Sciences, Associate Professor

**Year:** Dnipro, 2024–2025

**Thesis & Presentation:** The full text of the thesis and the presentation are available here: [`https://drive.google.com/drive/u/0/folders/1HIbxjHmAHGBuK5L8ng6NTC0_ciflplc4`](https://drive.google.com/drive/u/0/folders/1HIbxjHmAHGBuK5L8ng6NTC0_ciflplc4)

## Key Features

* **GUI Interface:** User-friendly desktop application built with `tkinter` for interacting with the model and viewing results.

* **Image Analysis:** Analyze one or two leaf images simultaneously with predicted class and confidence percentage (`analyze_image`, `analyze_images`, `display_images`).

* **Model Training & Loading:** Train a 9-layer Convolutional Neural Network (CNN) from scratch or load a pre-trained model (`train_model`, `load_trained_model`).

* **Metrics Visualization:** Built-in accuracy and loss plots rendered directly inside the GUI (`plot_metrics`, `show_graphs`).

* **Training History:** Automatic saving and loading of training metrics in JSON format (`save_training_history`, `load_training_history`).

* **Real-time Logging:** Redirects console output to the GUI log window and allows saving logs to a text file (`RedirectOutput`, `process_log_queue`, `save_logs_to_file`).

## Data & Pre-trained Models

* **Original Dataset:** The project is based on the **New Plant Diseases Dataset** ([Kaggle](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset/data)), which contains over 87,000 JPG images (`256×256` px) across 38 classes of healthy and diseased plant leaves. The original source repository is the **PlantVillage Dataset** on GitHub ([`spMohanty/PlantVillage-Dataset`](https://github.com/spMohanty/PlantVillage-Dataset)).

* **Subset Used for Training:** Due to computational resource limitations, the dataset was narrowed down to **2,000 images of apple leaves** across **4 classes**:

  * `Apple___Apple_scab`

  * `Apple___Black_rot`

  * `Apple___Cedar_apple_rust`

  * `Apple___healthy`

* **Data Split:**

  * **Train (70%):** 1,400 images (350 per class)

  * **Validation (15%):** 300 images (75 per class)

  * **Test (15%):** 300 images (75 per class)

* **Model Results:** Achieved **92.67% accuracy** on the test dataset (`loss: 0.3768`) after 10 epochs of training.

* **Downloads (Google Drive):**

  * The used dataset folders (`train/`, `validation/`, `test/`) can be downloaded here: [`https://drive.google.com/drive/u/0/folders/1K1wQnqHvUIgEcQ8kXjlh-x5b5ppPkgiU`](https://drive.google.com/drive/u/0/folders/1K1wQnqHvUIgEcQ8kXjlh-x5b5ppPkgiU)

  * The pre-trained model files (`plant_disease_model.h5`, `best_model.h5`) trained on the subset above can be downloaded here: [`https://drive.google.com/drive/u/0/folders/1K1wQnqHvUIgEcQ8kXjlh-x5b5ppPkgiU`](https://drive.google.com/drive/u/0/folders/1K1wQnqHvUIgEcQ8kXjlh-x5b5ppPkgiU)

## Tech Stack

* **Language:** Python `3.10.11`

* **Main Libraries:**

  * `tensorflow==2.15.1` & `keras==2.15.0` — building, training, and loading the CNN model

  * `numpy==1.26.4` — numerical operations and image array processing

  * `pillow==12.3.0` — image loading, resizing, and display in GUI

  * `matplotlib==3.10.9` — plotting accuracy and loss graphs

  * `tkinter` — standard Python library for the desktop GUI

* All required dependencies and their exact versions are listed in `requirements.txt`.

## Preparation Before Running

Choose the option that fits your goal:

1. **To use the pre-trained model (inference only):** Download **only** the `plant_disease_model.h5` file from Google Drive and place it in the project root directory. The dataset is **not** required in this case.

2. **To train the model from scratch:** Download the dataset folders (`train/`, `validation/`, `test/`) from Google Drive and place them in the project root directory. The application will automatically generate and save the trained model files during the training process.

## Installation & Running

### Option 1: Quick Start (Windows)

Run the `run.bat` script. It will automatically set up the virtual environment, install the required dependencies from `requirements.txt`, and launch the application.

### Option 2: Manual Setup

1. Install the required dependencies:

   ```
   pip install -r requirements.txt
   
   ```

2. Run the application:

   ```
   python main.py
   
   ```

---

# Програмна реалізація технології нейронної мережі для розпізнавання та каталогізації хвороб рослин за зображенням листя

**Кваліфікаційна робота магістра**

**Університет:** Український державний університет науки та технологій

**Факультет:** Прикладних комп’ютерних технологій

**Кафедра:** Інформаційних технологій і систем

**Освітня програма:** Інформаційні управляючі системи та технології

**Спеціальність:** 122 - Комп’ютерні науки

**Виконала:** Анастасія Лизогуб (група КН04-23-М)

**Керівник:** Катерина Островська, к.т.н., доцент

**Рік:** Дніпро, 2024–2025

**Дипломна робота та презентація:** З текстом самої дипломної роботи та презентацією можна ознайомитися за посиланням: [`https://drive.google.com/drive/u/0/folders/1HIbxjHmAHGBuK5L8ng6NTC0_ciflplc4`](https://drive.google.com/drive/u/0/folders/1HIbxjHmAHGBuK5L8ng6NTC0_ciflplc4)

## Основні можливості

* **Графічний інтерфейс (GUI):** простий у використанні десктопний додаток на базі `tkinter`.

* **Аналіз зображень:** одночасний аналіз одного або двох зображень листків із виведенням прогнозованого класу та ймовірності у відсотках (`analyze_image`, `analyze_images`, `display_images`).

* **Навчання та завантаження моделі:** тренування 9-шарової згорткової нейронної мережі (CNN) з нуля або завантаження вже збереженої моделі (`train_model`, `load_trained_model`).

* **Візуалізація метрик:** побудова графіків точності та втрат безпосередньо у вікні додатку (`plot_metrics`, `show_graphs`).

* **Історія навчання:** автоматичне збереження та завантаження історії навчання у форматі JSON (`save_training_history`, `load_training_history`).

* **Логування в реальному часі:** перенаправлення консольного виводу у вікно логів GUI із можливістю збереження у текстовий файл (`RedirectOutput`, `process_log_queue`, `save_logs_to_file`).

## Дані та навчені моделі

* **Основний датасет:** використано **New Plant Diseases Dataset** ([Kaggle](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset/data)), що містить понад 87 000 JPG-зображень (`256×256` px) у 38 класах здорових та уражених хворобами листків рослин. Вихідним джерелом також є репозиторій **PlantVillage Dataset** на GitHub ([`spMohanty/PlantVillage-Dataset`](https://github.com/spMohanty/PlantVillage-Dataset)).

* **Фактична вибірка для навчання:** через обмеження обчислювальних ресурсів датасет було звужено до **2 000 зображень листя яблуні** у **4 класах**:

  * `Apple___Apple_scab`

  * `Apple___Black_rot`

  * `Apple___Cedar_apple_rust`

  * `Apple___healthy`

* **Розподіл вибірки:**

  * **Train (70%):** 1 400 зображень (по 350 на клас)

  * **Validation (15%):** 300 зображень (по 75 на клас)

  * **Test (15%):** 300 зображень (по 75 на клас)

* **Результати моделі:** точність на тестових даних становить **92.67%** (`loss: 0.3768`) після 10 епох навчання.

* **Завантаження (Google Drive):**

  * Використані датасети (`train/`, `validation/`, `test/`) можна завантажити за посиланням: [`https://drive.google.com/drive/u/0/folders/1K1wQnqHvUIgEcQ8kXjlh-x5b5ppPkgiU`](https://drive.google.com/drive/u/0/folders/1K1wQnqHvUIgEcQ8kXjlh-x5b5ppPkgiU)

  * Файли вже тренованої моделі (`plant_disease_model.h5`, `best_model.h5`) на зазначеному неповному датасеті можна завантажити тут: [`https://drive.google.com/drive/u/0/folders/1K1wQnqHvUIgEcQ8kXjlh-x5b5ppPkgiU`](https://drive.google.com/drive/u/0/folders/1K1wQnqHvUIgEcQ8kXjlh-x5b5ppPkgiU)

## Стек технологій

* **Мова програмування:** Python `3.10.11`

* **Основні бібліотеки:**

  * `tensorflow==2.15.1` та `keras==2.15.0` — створення, навчання та завантаження нейронної мережі

  * `numpy==1.26.4` — робота з масивами та попередня обробка зображень

  * `pillow==12.3.0` — завантаження, масштабування та відображення зображень у GUI

  * `matplotlib==3.10.9` — побудова графіків точності та втрат

  * `tkinter` — стандартна бібліотека Python для створення графічного інтерфейсу

* Усі необхідні залежності та їх точні версії вказані у файлі `requirements.txt`.

## Підготовка перед запуском

Оберіть потрібний варіант залежно від вашої мети:

1. **Якщо ви хочете запустити вже навчену модель:** завантажте **лише** файл `plant_disease_model.h5` із Google Drive та помістіть його у кореневу папку проєкту. Датасет у цьому випадку **не потрібен**.

2. **Якщо ви хочете навчати модель з нуля:** завантажте датасет (папки `train/`, `validation/`, `test/`) із Google Drive та помістіть їх у кореневу папку проєкту. Файли навченої моделі програма створить і збереже автоматично після завершення навчання.

## Встановлення та запуск

### Варіант 1: Швидкий старт (Windows)

Запустіть файл `run.bat` — він автоматично налаштує середовище, встановить необхідні бібліотеки з `requirements.txt` та запустить програму.

### Варіант 2: Ручний запуск

1. Встановіть необхідні бібліотеки:

   ```
   pip install -r requirements.txt
   
   ```

2. Запустіть додаток:

   ```
   python main.py
   
   ```