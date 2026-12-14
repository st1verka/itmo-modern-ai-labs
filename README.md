# Современные методы искусственного интеллекта

Университет ИТМО · Ивановский Роман Евгеньевич · К3320

| Работа и инструкция по запуску | Отчёт | Материалы |
| --- | --- | --- |
| [01 · Классические методы и перенос обучения](labs/lab01/) | [PDF](labs/lab01/report/Отчет_Лабораторная_работа_1.pdf) · [DOCX](labs/lab01/report/Отчет_Лабораторная_работа_1.docx) | [Код](labs/lab01/tasks/) · [Результаты](labs/lab01/results/) · [Снимки](labs/lab01/screenshots/) |
| [02 · Обработка текста и DistilBERT](labs/lab02/) | [PDF](labs/lab02/report/Отчёт_Лабораторная_работа_2.pdf) | [Код](labs/lab02/tasks/) · [Результаты](labs/lab02/results/) · [Снимки](labs/lab02/screenshots/) |
| [03 · Генерация текста с Transformer](labs/lab03/) | [PDF](labs/lab03/report/Отчёт_Лабораторная_работа_3.pdf) | [Обучение](labs/lab03/train.py) · [Веса](labs/lab03/models/) · [Результаты](labs/lab03/results/) · [Снимки](labs/lab03/screenshots/) |
| [04 · FastAPI и Docker](labs/lab04/) | [PDF](labs/lab04/report/Отчёт_Лабораторная_работа_4.pdf) | [API](labs/lab04/app.py) · [Результаты](labs/lab04/results/) · [Снимки](labs/lab04/screenshots/) |

## Запуск

В каждой папке есть README с командами и отдельный список зависимостей. Для работ 1–3 используйте независимые виртуальные окружения. Корневой requirements.txt оставлен для совместимости с командами первой работы.

Для запуска сервиса из четвёртой работы достаточно Docker. Веса декодера из третьей работы уже включены в контекст сборки.

~~~sh
cd labs/lab04
docker build -t lab04:1 .
docker run --rm -p 127.0.0.1:8000:8000 lab04:1
~~~

После старта откройте [Swagger UI](http://localhost:8000/docs). Для POST /predict можно использовать тело запроса `{"prompt":"ROMEO:","max_new_tokens":16}`.

[Проверка Docker в GitHub Actions](https://github.com/st1verka/itmo-modern-ai-labs/actions/workflows/lab04.yml)
