# Лабораторная работа 4. Tiny Shakespeare API

[Все работы](../../) · [Отчёт PDF](report/Отчёт_Лабораторная_работа_4.pdf) · [Журналы](results/) · [Скриншоты](screenshots/)

Сервис использует [модель из ЛР3](../lab03/). В [контрольном запуске](https://github.com/st1verka/itmo-modern-ai-labs/actions/runs/49204971829) среднее время ответа на 15 запросов составило 9,92 мс.

## Запуск

Из корня репозитория выполните

~~~sh
cd labs/lab04
docker build -t lab04:1 .
docker run -d --name lab04 -p 127.0.0.1:8000:8000 lab04:1
docker logs lab04
curl http://localhost:8000/health
~~~

Дождитесь сообщения Application startup complete. Откройте http://localhost:8000/docs
и выберите POST /predict, Try it out, Execute.
Пример тела запроса — {"prompt":"ROMEO:","max_new_tokens":16}.
Допустимо от 1 до 64 новых токенов. Пустая строка и неизвестные токены дают 422.
Модель из ЛР3 обучена на Tiny Shakespeare, использует сокращённый словарь
токенизатора roneneldan/TinyStories-1M и генерирует английский текст жадным поиском.

Для тестов на хосте установите Python 3.12 и выполните
~~~sh
python -m pip install requests==2.32.5 playwright
python client.py
python swagger.py
docker stop lab04
~~~
Для снимков требуется Chrome на Linux или Edge на Windows.
В GitHub Actions скрипт test.sh запускается в Xvfb с xterm и ImageMagick.
Результаты доступны в артефакте evidence. Сервис предназначен для локальных тестов.
