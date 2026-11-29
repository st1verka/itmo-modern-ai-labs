from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
WORDS = ("running", "runs", "ran", "studies", "studying", "calves", "wolves",
         "better", "organization", "organizational", "university", "universities")


def publish(filename, lines):
    text = "\n".join(lines) + "\n"
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    (results / filename).write_text(text, encoding="utf-8")
    print(text, end="")


def brown_chunks(word_count=1000, chunk_size=50):
    from nltk.corpus import brown

    words = brown.words()[:word_count]
    return [" ".join(words[start:start + chunk_size])
            for start in range(0, len(words), chunk_size)]
