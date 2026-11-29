from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

from common import ROOT, SEED, publish

CATEGORIES = ("comp.graphics", "rec.autos", "rec.sport.hockey", "sci.med", "sci.space")
EXAMPLES = (
    ("comp.graphics", "The renderer computes shadows for every triangle in the scene."),
    ("rec.autos", "The mechanic replaced the brake pads and checked the transmission."),
    ("rec.sport.hockey", "The goalie blocked the puck in the final period of the playoff game."),
    ("sci.med", "The physician is reviewing the side effects of the prescribed medication."),
    ("sci.space", "The satellite entered orbit after the rocket launched from the space center."),
)


def main():
    training = fetch_20newsgroups(subset="train", categories=CATEGORIES,
                                  remove=("headers", "footers", "quotes"),
                                  random_state=SEED, data_home=str(ROOT / ".cache" / "sklearn"))
    model = make_pipeline(CountVectorizer(), TfidfTransformer(), MultinomialNB())
    model.fit(training.data, training.target)
    predicted = model.predict([text for _, text in EXAMPLES])
    lines = ["06. Category prediction", f"Training documents: {len(training.data)}",
             f"Categories: {', '.join(training.target_names)}"]
    for (expected, sentence), label in zip(EXAMPLES, predicted):
        lines.extend([sentence, f"  expected: {expected} | predicted: {training.target_names[label]}"])
    publish("06_category_prediction.txt", lines)


if __name__ == "__main__":
    main()
