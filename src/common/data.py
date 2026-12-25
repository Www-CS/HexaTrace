"""Read grouped JSONL records and write predictions in the evaluation format."""

import json

from src.common.constants import LABELS


def load_records(path):
    records = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            record = json.loads(line)
            if (
                not isinstance(record, dict)
                or not isinstance(record.get("group_id"), str)
                or not record["group_id"]
                or not isinstance(record.get("text"), str)
                or not record["text"].strip()
                or type(record.get("label")) is not int
                or record["label"] not in LABELS
            ):
                raise ValueError(f"{path}:{line_number}: invalid group_id, text or label")
            records.append(record)
    if not records:
        raise ValueError(f"Empty dataset: {path}")
    return records


def write_labels(path, labels):
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for label in labels:
            file.write(json.dumps({"label": label}) + "\n")
