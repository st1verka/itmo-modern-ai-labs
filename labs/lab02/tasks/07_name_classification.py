from nltk import NaiveBayesClassifier
from nltk.classify import accuracy
from nltk.corpus import names
from sklearn.model_selection import GroupShuffleSplit

from common import SEED, publish

EXAMPLES = ("Amelia", "Mark", "Sophia", "Lucas", "Jordan")


def features(name, length):
    return {"suffix": name.lower()[-length:]}


def main():
    examples = {name.lower() for name in EXAMPLES}
    data = [(name, label)
            for label in ("male", "female")
            for name in names.words(f"{label}.txt")
            if name.lower() not in examples]
    # Keep duplicate spellings in one split while retaining ambiguous labels.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    train, test = next(splitter.split(data, groups=[name.lower() for name, _ in data]))
    scores = {}
    lines = ["07. Name classification", f"Train: {len(train)} | test: {len(test)}",
             f"{'N':<4} {'Accuracy':<11}" + "".join(f"{name:>10}" for name in EXAMPLES)]
    for length in range(1, 6):
        train_set = [(features(data[index][0], length), data[index][1]) for index in train]
        test_set = [(features(data[index][0], length), data[index][1]) for index in test]
        model = NaiveBayesClassifier.train(train_set)
        scores[length] = accuracy(model, test_set)
        predictions = [model.classify(features(name, length)) for name in EXAMPLES]
        lines.append(f"{length:<4} {scores[length]:<11.2%}" + "".join(f"{p:>10}" for p in predictions))
    best = max(scores, key=scores.get)
    lines.append(f"Best N on the held-out split: {best} ({scores[best]:.2%})")
    publish("07_name_classification.txt", lines)


if __name__ == "__main__":
    main()
