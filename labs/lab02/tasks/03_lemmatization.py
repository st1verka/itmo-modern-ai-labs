from nltk.stem import WordNetLemmatizer

from common import WORDS, publish


def main():
    lemmatizer = WordNetLemmatizer()
    lines = ["03. Lemmatization", f"{'Word':<17} {'Noun':<17} Verb"]
    for word in WORDS:
        noun = lemmatizer.lemmatize(word, pos="n")
        verb = lemmatizer.lemmatize(word, pos="v")
        lines.append(f"{word:<17} {noun:<17} {verb}")
    publish("03_lemmatization.txt", lines)


if __name__ == "__main__":
    main()
