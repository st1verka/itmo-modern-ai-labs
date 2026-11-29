from contextlib import redirect_stdout
from io import StringIO

from nltk.classify import NaiveBayesClassifier
from nltk.corpus import movie_reviews
from nltk.tokenize import word_tokenize
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

from common import SEED, publish

EXAMPLES = (
    "The performances were wonderful and the ending was deeply moving.",
    "The plot was painfully slow and the dialogue was terrible.",
    "I expected a disaster, but the film surprised me with its warmth and humor.",
    "The visuals were beautiful, but I never cared about any of the characters.",
)


def features(words):
    return {word.lower(): True for word in words if word.isalpha()}


def main():
    data = [(features(movie_reviews.words(fileid)), label)
            for label in ("pos", "neg") for fileid in movie_reviews.fileids(label)]
    train, test = train_test_split(data, test_size=0.20, random_state=SEED,
                                   stratify=[label for _, label in data])
    model = NaiveBayesClassifier.train(train)
    true = [label for _, label in test]
    predicted = model.classify_many([values for values, _ in test])
    precision, recall, f1, _ = precision_recall_fscore_support(
        true, predicted, average="macro", zero_division=0)
    lines = ["08. Movie review sentiment", f"Train: {len(train)} | test: {len(test)}",
             f"Accuracy: {accuracy_score(true, predicted):.2%}",
             f"Macro precision: {precision:.2%} | macro recall: {recall:.2%} | macro F1: {f1:.2%}",
             "", "20 most informative words (model likelihood ratios):"]
    with redirect_stdout(StringIO()) as display:
        model.show_most_informative_features(20)
    lines.extend(display.getvalue().splitlines()[1:])
    lines.extend(["", "Predictions for original examples:"])
    for sentence in EXAMPLES:
        distribution = model.prob_classify(features(word_tokenize(sentence)))
        lines.extend([sentence, f"  {distribution.max()} | pos={distribution.prob('pos'):.2%}"
                                f" | neg={distribution.prob('neg'):.2%}"])
    publish("08_sentiment_analysis.txt", lines)


if __name__ == "__main__":
    main()
