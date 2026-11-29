from nltk.stem import LancasterStemmer, PorterStemmer, SnowballStemmer

from common import WORDS, publish


def main():
    stemmers = (PorterStemmer(), LancasterStemmer(), SnowballStemmer("english"))
    lines = ["02. Stemming", f"{'Word':<17} {'Porter':<17} {'Lancaster':<17} Snowball"]
    for word in WORDS:
        porter, lancaster, snowball = [stemmer.stem(word) for stemmer in stemmers]
        lines.append(f"{word:<17} {porter:<17} {lancaster:<17} {snowball}")
    publish("02_stemming.txt", lines)


if __name__ == "__main__":
    main()
