# Лабораторная работа № 2. Задачи NLP

Задания 1–9 используют NLTK, scikit-learn и gensim. В задании 10 базовая DistilBERT дообучается на IMDb средствами Hugging Face.

## Запуск в PowerShell

Все команды ниже запускаются из папки `labs/lab02`. Для единого окружения с готовым пакетом gensim на Windows используйте Python 3.13. Вариант установки с CPU:

```powershell
uv venv --python 3.13 .venv
uv pip install --python ./.venv/Scripts/python.exe --only-binary :all: -r requirements.txt
```

Для NVIDIA с поддержкой CUDA 13.0 используйте эту команду установки в созданное окружение:

```powershell
uv pip install --python ./.venv/Scripts/python.exe --only-binary :all: -r requirements.txt 'torch==2.14.1+cu130' --index https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match
```

После установки:

```powershell
$labPython = './.venv/Scripts/python.exe'
$env:NLTK_DATA = Join-Path (Get-Location) '.cache/nltk'
& $labPython tasks/prepare_nltk.py
```

Текущая локальная копия уже настроена. У неё основное окружение использует Python 3.14, а для задания 9 есть `.venv-lda` с Python 3.13. При первом запуске задания 6 потребуется доступ к источнику 20 Newsgroups, а для задания 10 — к Hugging Face Hub. Результат каждого задания выводится в терминал и сохраняется в `results/`.

## Скриншоты

Сначала выполните команды настройки переменных выше. Если корпуса уже скачаны, повторный запуск `tasks/prepare_nltk.py` можно пропустить. Снимайте терминал сразу после завершения указанной команды. Сохраните свои изображения в `screenshots/` в формате PNG. Для длинного вывода можно сделать два снимка одного задания с суффиксами `_a` и `_b`.

| Файл | Команда | Что должно быть видно |
| --- | --- | --- |
| `01_tokenization.png` | `& $labPython tasks/01_tokenization.py` | Исходный текст и три списка токенов |
| `02_stemming.png` | `& $labPython tasks/02_stemming.py` | Исходные слова и три столбца стеммеров |
| `03_lemmatization.png` | `& $labPython tasks/03_lemmatization.py` | Столбцы Noun и Verb |
| `04_chunking.png` | `& $labPython tasks/04_chunking.py` | Число чанков и их фрагменты |
| `05_bag_of_words.png` | `& $labPython tasks/05_bag_of_words.py` | Размер матрицы, названия столбцов и счётчики |
| `06_category_prediction.png` | `& $labPython tasks/06_category_prediction.py` | Пять категорий, предложения, ожидаемые и предсказанные метки |
| `07_name_classification.png` | `& $labPython tasks/07_name_classification.py` | Accuracy и предсказания для всех пяти N, лучший N |
| `08_sentiment_analysis.png` | `& $labPython tasks/08_sentiment_analysis.py` | Метрики и 20 информативных слов на первом снимке, тексты и вероятности на втором |
| `09_lda_topics.png` | `& ./.venv-lda/Scripts/python.exe tasks/09_lda_topics.py` | Обе темы, по пять слов и их веса. В едином окружении используйте `$labPython` |
| `10_hugging_face.png` | `Get-Content results/10_hugging_face.txt` | Размеры выборок, метрики валидации и теста, предсказания на собственных текстах |

В десятом пункте команда для скриншота показывает сохранённый результат. Чтобы самостоятельно повторить обучение, запустите `& $labPython tasks/10_hugging_face.py`. По умолчанию используются полные выборки. Для быстрого прогона отдельно предусмотрены параметры `--train-limit`, `--validation-limit`, `--test-limit`.

## Коммиты по этапам

Команды запускаются **из корня репозитория**. Перед каждым коммитом проверьте `git diff --cached --stat`. Если в индексе есть посторонние файлы, используйте отдельный коммит для них.

### 1. Подготовка текста и Bag of Words

```powershell
git add -- labs/lab02/.gitignore labs/lab02/README.md labs/lab02/requirements.txt labs/lab02/tasks/common.py labs/lab02/tasks/prepare_nltk.py 'labs/lab02/tasks/0[1-5]_*.py' 'labs/lab02/results/0[1-5]_*.txt' labs/lab02/results/05_bag_of_words.csv
git diff --cached --stat
git commit -m "Лабораторная 2: добавить обработку текста и Bag of Words"
```

### 2. Классификаторы и тематическое моделирование

```powershell
git add -- labs/lab02/data/lab02_data.txt 'labs/lab02/tasks/0[6-9]_*.py' 'labs/lab02/results/0[6-9]_*.txt'
git diff --cached --stat
git commit -m "Лабораторная 2: добавить классификацию текстов и LDA"
```

### 3. Дообучение DistilBERT

```powershell
git add -- labs/lab02/tasks/10_hugging_face.py labs/lab02/results/10_hugging_face.txt
git diff --cached --stat
git commit -m "Лабораторная 2: дообучить DistilBERT на отзывах IMDb"
```

### 4. Отчёт и скриншоты

После вставки своих скриншотов в отчёт и проверки ссылки на репозиторий:

```powershell
git add -- labs/lab02/report labs/lab02/screenshots
git diff --cached --stat
git commit -m "Лабораторная 2: добавить отчёт и скриншоты"
```
