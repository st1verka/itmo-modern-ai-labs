import nltk

from common import ROOT

NLTK_DIR = ROOT / ".cache" / "nltk"
RESOURCES = ("punkt_tab", "wordnet", "brown", "names", "movie_reviews", "stopwords")


def main():
    NLTK_DIR.mkdir(parents=True, exist_ok=True)
    for resource in RESOURCES:
        nltk.download(resource, download_dir=str(NLTK_DIR), raise_on_error=True)


if __name__ == "__main__":
    main()
