from gensim.corpora import Dictionary
from gensim.models import LdaModel
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
from nltk.tokenize import RegexpTokenizer

from common import ROOT, SEED, publish


def main():
    source = (ROOT / "data" / "lab02_data.txt").read_text(encoding="utf-8")
    documents = [line for line in source.splitlines() if line.strip()]
    tokenizer = RegexpTokenizer(r"[A-Za-z]+")
    stemmer = SnowballStemmer("english")
    excluded = set(stopwords.words("english"))
    tokens = [[stemmer.stem(word) for word in tokenizer.tokenize(line.lower())
               if word not in excluded] for line in documents]
    dictionary = Dictionary(tokens)
    corpus = [dictionary.doc2bow(document) for document in tokens]
    model = LdaModel(corpus, num_topics=2, id2word=dictionary, passes=25, random_state=SEED)
    lines = ["09. Latent Dirichlet allocation", f"Documents: {len(corpus)} | terms: {len(dictionary)}",
             "Topics: 2 | passes: 25"]
    for index in range(model.num_topics):
        lines.append(f"Topic {index + 1}:")
        lines.extend(f"  {word:<16} {weight:.6f}" for word, weight in model.show_topic(index, topn=5))
    lines.extend(["", "Document  P(topic 1)  P(topic 2)"])
    for index, document in enumerate(corpus, 1):
        probabilities = dict(model.get_document_topics(document, minimum_probability=0))
        lines.append(f"{index:>8}  {probabilities[0]:>10.4f}  {probabilities[1]:>10.4f}")
    publish("09_lda_topics.txt", lines)


if __name__ == "__main__":
    main()
