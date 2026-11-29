import csv

from sklearn.feature_extraction.text import CountVectorizer

from common import ROOT, brown_chunks, publish


def main():
    documents = dict(enumerate(brown_chunks(), start=1))
    vectorizer = CountVectorizer()
    matrix = vectorizer.fit_transform(documents.values())
    terms = vectorizer.get_feature_names_out()
    table = matrix.toarray()
    preview_columns = table.sum(axis=0).argsort(kind="stable")[-8:][::-1]
    lines = ["05. Bag of Words (Brown)", f"Matrix shape: {matrix.shape[0]} x {matrix.shape[1]}",
             f"Nonzero cells: {matrix.nnz} / {table.size}", "Preview (8 most frequent terms):",
             f"{'Chunk':<8}" + "".join(f"{terms[col]:>9}" for col in preview_columns)]
    for index, row in zip(documents, table):
        lines.append(f"{index:<8}" + "".join(f"{row[col]:>9}" for col in preview_columns))
    lines.append("Full matrix: results/05_bag_of_words.csv")
    publish("05_bag_of_words.txt", lines)
    with (ROOT / "results" / "05_bag_of_words.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["chunk", *terms])
        writer.writerows([index, *row] for index, row in zip(documents, table))


if __name__ == "__main__":
    main()
