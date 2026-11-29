import argparse
import os

from common import ROOT, SEED, publish

os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))

import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

MODEL_ID = "distilbert/distilbert-base-uncased"
DATASET_ID = "stanfordnlp/imdb"
LABELS = {0: "negative", 1: "positive"}
EXAMPLES = (
    ("positive", "I expected a disaster, but the film surprised me with its warmth and humor."),
    ("negative", "The plot was painfully slow and the dialogue was terrible."),
    ("negative", "The visuals were beautiful, but I never cared about any of the characters."),
    ("positive", "The first act felt slow, but the inventive ending made the whole film worthwhile."),
    ("positive", "Great performances and a moving ending made this film worth watching twice."),
    ("negative", "The trailer was excellent. Unfortunately, the film itself was a waste of time."),
)


def metrics(prediction):
    labels = prediction.label_ids
    predicted = prediction.predictions.argmax(axis=-1)
    return {
        "accuracy": accuracy_score(labels, predicted),
        "f1": f1_score(labels, predicted, average="macro"),
    }


def limit_dataset(dataset, size):
    if size is None or size >= len(dataset):
        return dataset
    return dataset.train_test_split(
        train_size=size, seed=SEED, stratify_by_column="label")["train"]


def arguments():
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT for IMDb sentiment.")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--test-limit", type=int)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not 8 <= args.max_length <= 512:
        parser.error("Use positive epochs and batch size, and a max length from 8 to 512.")
    if any(limit is not None and limit < 4 for limit in
           (args.train_limit, args.validation_limit, args.test_limit)):
        parser.error("Dataset limits must be at least 4.")
    return args


def main():
    args = arguments()
    set_seed(SEED)
    dataset = load_dataset(DATASET_ID)
    held_out = dataset["train"].train_test_split(
        test_size=0.10, seed=SEED, stratify_by_column="label")
    splits = {
        "train": limit_dataset(held_out["train"], args.train_limit),
        "validation": limit_dataset(held_out["test"], args.validation_limit),
        "test": limit_dataset(dataset["test"], args.test_limit),
    }
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID, num_labels=2, id2label=LABELS,
        label2id={label: index for index, label in LABELS.items()})

    def tokenize(batch):
        texts = [text.replace("<br />", " ") for text in batch["text"]]
        return tokenizer(texts, truncation=True, max_length=args.max_length)

    encoded = {name: split.map(tokenize, batched=True, remove_columns=["text"])
               for name, split in splits.items()}
    reduced = any(limit is not None for limit in
                  (args.train_limit, args.validation_limit, args.test_limit))
    output = ROOT / "model" / ("distilbert-imdb-sample" if reduced else "distilbert-imdb")
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(output), learning_rate=2e-5, weight_decay=0.01,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size * 2,
            num_train_epochs=args.epochs, eval_strategy="no", save_strategy="no",
            logging_steps=100, seed=SEED, report_to="none",
            bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        ),
        train_dataset=encoded["train"],
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=metrics,
    )
    device = trainer.args.device
    print(f"Device: {device} | " + " | ".join(f"{n}: {len(s)}" for n, s in splits.items()), flush=True)
    trainer.train()
    validation = trainer.evaluate(encoded["validation"], metric_key_prefix="validation")
    test = trainer.evaluate(encoded["test"], metric_key_prefix="test")
    if not reduced:
        trainer.save_model(str(output))

    model.eval()
    batch = tokenizer([text for _, text in EXAMPLES], padding=True, truncation=True,
                      max_length=args.max_length, return_tensors="pt").to(device)
    with torch.inference_mode():
        probabilities = model(**batch).logits.float().softmax(dim=-1).cpu()
    lines = [
        "10. Hugging Face: fine-tuning DistilBERT on IMDb",
        f"Model: {MODEL_ID} | dataset: {DATASET_ID}",
        f"Run: {'reduced splits' if reduced else 'full splits'} | device: {device} | seed: {SEED}",
        " | ".join(f"{name}: {len(split):,}" for name, split in splits.items()),
        f"Epochs: {args.epochs} | batch: {args.batch_size} | max tokens: {args.max_length} | LR: 2e-5",
        f"Validation: Accuracy = {validation['validation_accuracy']:.2%} | macro F1 = {validation['validation_f1']:.2%}",
        f"Test:       Accuracy = {test['test_accuracy']:.2%} | macro F1 = {test['test_f1']:.2%}",
        "", "Predictions for original examples (expected label is assigned manually):",
    ]
    for (expected, text), row in zip(EXAMPLES, probabilities):
        predicted = LABELS[int(row.argmax())]
        lines.extend([text, f"  expected: {expected} | predicted: {predicted}"
                            f" | pos={row[1]:.2%} | neg={row[0]:.2%}"])
    filename = "10_hugging_face_sample.txt" if reduced else "10_hugging_face.txt"
    publish(filename, lines)


if __name__ == "__main__":
    main()
