# Лабораторная работа № 1. Классические методы и перенос обучения

[Все работы](../../) · [Отчёт PDF](report/Отчет_Лабораторная_работа_1.pdf) · [Отчёт DOCX](report/Отчет_Лабораторная_работа_1.docx)

В [tasks](tasks/) находятся девять программ для подготовки данных, классификации, регрессии и переноса обучения. [Исходные данные](data/), [результаты](results/) и [скриншоты](screenshots/) сгруппированы по заданиям. Функции визуализации находятся в [utilities.py](utilities.py).

## Запуск в PowerShell

Из каталога labs/lab01 выполните

~~~powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe tasks/01_preprocessing.py
~~~

Для другого задания замените имя скрипта. Девятое задание использует PyTorch и torchvision, для загрузки данных нужен интернет.
