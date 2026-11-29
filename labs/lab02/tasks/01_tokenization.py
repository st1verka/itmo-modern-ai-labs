from nltk.tokenize import WordPunctTokenizer, sent_tokenize, word_tokenize

from common import publish


def main():
    source = "Dr. Lee can't join us at 3:30 p.m. Is the meeting still on? Yes, it's online!"
    publish("01_tokenization.txt", [
        "01. Tokenization", f"Input: {source}",
        f"sent_tokenize: {sent_tokenize(source)}",
        f"word_tokenize: {word_tokenize(source)}",
        f"WordPunctTokenizer: {WordPunctTokenizer().tokenize(source)}",
    ])


if __name__ == "__main__":
    main()
