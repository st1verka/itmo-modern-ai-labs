# Лабораторная работа № 3. Разработка генеративной модели

[Все работы](../../) · [Отчёт PDF](report/Отчёт_Лабораторная_работа_3.pdf) · [Результаты](results/) · [Скриншоты](screenshots/)

[train.py](train.py) обучает декодер с нуля и дообучает [TinyStories-1M](https://huggingface.co/roneneldan/TinyStories-1M) на [Tiny Shakespeare](https://huggingface.co/datasets/karpathy/tiny_shakespeare). Обе модели используют контекст 64 и общий словарь из 11 706 токенов.

| Модель | Лучшая PPL на валидации | Эпоха | PPL после 6 эпох |
| --- | ---: | ---: | ---: |
| [Собственный Transformer](results/Scratch.json) | 543,58 | 3 | 599,60 |
| [GPT-Neo](results/Transfer.json) | 477,32 | 4 | 505,40 |

В [models](models/) сохранены итоговые веса, конфигурация GPT-Neo и токенизатор. Каждый файл PT содержит weights и vocab. Для запуска готового декодера см. [сервис ЛР4](../lab04/).

## Повторное обучение

В Windows нужны PowerShell, uv, curl.exe и доступ к сети. Из каталога labs/lab03 выполните

~~~powershell
./reproduce.ps1
~~~

Скрипт подготовит окружение Python 3.12, загрузит корпус и базовую модель, затем запустит обе серии на CPU. Новые файлы Scratch.pt, Transfer.pt, Scratch.json, Transfer.json и run.txt появятся рядом с train.py. Сохранённые результаты в models и results останутся без изменений.
