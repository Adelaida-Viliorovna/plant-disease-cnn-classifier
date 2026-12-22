@echo off
chcp 65001 > nul
echo Перевірка віртуального середовища...

if not exist "venv" (
    echo Створення віртуального середовища на Python 3.10...
    py -3.10 -m venv venv
    echo Встановлення бібліотек із requirements.txt...
    call venv\Scripts\activate
    python -m pip install --upgrade pip
    pip install -r requirements.txt
) else (
    call venv\Scripts\activate
)

echo Запуск програми...
python main.py
pause
