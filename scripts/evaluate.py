import argparse
import json
from pathlib import Path


LABEL_NAMES = {
    0: "HWT",
    1: "LGT",
    2: "HLT",
}

VALID_LABELS = set(LABEL_NAMES)


def load_labels(path, field_name):
    labels = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{path} line {line_number} contains invalid JSON"
                ) from error

            if isinstance(record, dict):
                if field_name not in record:
                    raise ValueError(
                        f"{path} line {line_number} is missing field "
                        f"{field_name!r}"
                    )
                label = record[field_name]
            else:
                label = record

            if type(label) is not int or label not in VALID_LABELS:
                raise ValueError(
                    f"{path} line {line_number} has invalid label {label!r}"
                )

            labels.append(label)

    return labels


def calculate_metrics(gold_labels, predicted_labels):
    if len(gold_labels) != len(predicted_labels):
        raise ValueError(
            "Gold and prediction counts differ. Got "
            f"{len(gold_labels)} != {len(predicted_labels)}"
        )

    if not gold_labels:
        raise ValueError("Empty evaluation set")

    confusion_matrix = [
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
    ]

    for gold, prediction in zip(
        gold_labels,
        predicted_labels,
    ):
        confusion_matrix[gold][prediction] += 1

    per_class = {}
    class_f1_scores = []

    for label in sorted(VALID_LABELS):
        true_positive = confusion_matrix[label][label]

        false_positive = sum(
            confusion_matrix[other_label][label]
            for other_label in VALID_LABELS
            if other_label != label
        )

        false_negative = sum(
            confusion_matrix[label][other_label]
            for other_label in VALID_LABELS
            if other_label != label
        )

        support = sum(confusion_matrix[label])

        precision_denominator = (
            true_positive + false_positive
        )
        recall_denominator = (
            true_positive + false_negative
        )

        precision = (
            true_positive / precision_denominator
            if precision_denominator
            else 0.0
        )

        recall = (
            true_positive / recall_denominator
            if recall_denominator
            else 0.0
        )

        f1_denominator = precision + recall

        f1 = (
            2 * precision * recall / f1_denominator
            if f1_denominator
            else 0.0
        )

        class_f1_scores.append(f1)

        per_class[str(label)] = {
            "name": LABEL_NAMES[label],
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }

    correct = sum(
        confusion_matrix[label][label]
        for label in VALID_LABELS
    )

    return {
        "sample_count": len(gold_labels),
        "accuracy": correct / len(gold_labels),
        "macro_f1": sum(class_f1_scores) / 3,
        "per_class": per_class,
        "confusion_matrix": confusion_matrix,
    }


def print_metrics(metrics):
    print("Samples:", metrics["sample_count"])
    print(f"Accuracy: {metrics['accuracy']:.6f}")
    print(f"Macro-F1: {metrics['macro_f1']:.6f}")
    print()

    for label in ["0", "1", "2"]:
        values = metrics["per_class"][label]
        print(
            f"{label}={values['name']}: "
            f"Precision={values['precision']:.6f}, "
            f"Recall={values['recall']:.6f}, "
            f"F1={values['f1']:.6f}, "
            f"Support={values['support']}"
        )

    print()
    print("Confusion matrix (rows = gold, columns = predictions)")

    for row in metrics["confusion_matrix"]:
        print(row)


def run_self_test():
    gold = [0, 1, 2] * 10

    perfect = calculate_metrics(gold, gold)
    assert perfect["accuracy"] == 1.0
    assert perfect["macro_f1"] == 1.0

    all_zero = calculate_metrics(
        gold,
        [0] * len(gold),
    )
    assert abs(all_zero["accuracy"] - 1 / 3) < 1e-12
    assert abs(all_zero["macro_f1"] - 1 / 6) < 1e-12

    print("Evaluator self-test passed")
    print("Perfect predictions Macro-F1: 1.000000")
    print("All-zero predictions Macro-F1: 0.166667")


def main():
    parser = argparse.ArgumentParser(
        description="Three-class evaluation for Track 1"
    )

    parser.add_argument("--gold", type=Path)
    parser.add_argument("--pred", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--self-test",
        action="store_true",
    )

    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.gold is None or args.pred is None:
        parser.error(
            "Evaluation requires --gold and --pred"
        )

    gold_labels = load_labels(args.gold, "label")
    predicted_labels = load_labels(
        args.pred,
        "label",
    )

    metrics = calculate_metrics(
        gold_labels,
        predicted_labels,
    )

    print_metrics(metrics)

    if args.output is not None:
        args.output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with args.output.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                metrics,
                file,
                ensure_ascii=False,
                indent=2,
            )

        print()
        print("Report saved to", args.output)


if __name__ == "__main__":
    main()