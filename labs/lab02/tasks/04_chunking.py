from common import brown_chunks, publish


def main():
    chunks = brown_chunks()
    lines = ["04. Brown corpus: first 1,000 tokens, 50 per chunk",
             f"Chunks: {len(chunks)}. Preview: first 50 characters per chunk."]
    lines.extend(f"{index:02d}. {chunk[:50]}" for index, chunk in enumerate(chunks[:20], 1))
    publish("04_chunking.txt", lines)


if __name__ == "__main__":
    main()
