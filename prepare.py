"""Build group-disjoint splits and training weights from the official train.json."""

import argparse
import collections
import hashlib
import json
import os
import random
import re
import unicodedata
from pathlib import Path

import numpy as np
import regex

from collections import Counter
from src.common.constants import MODEL_ID, REVISION
from src.common.data import load_records

HERE = Path(__file__).resolve().parent
TRAIN_SHA = "621a4648674b1674b5258fe1ec459aa7543291ed0150d6cb12051bcfefa5aa9b"
SPLIT_SHA = {
    "train": "69197d748c239194a6de9e7285bb42757abb6d48ef9c331257d838c6eae37972",
    "validation": "4e3ff8aad309df30d0ce74c55b90e8ba5c21f75467e2172d1a1f14aa4cdd5bf4",
}
SELECTED_SHA = "8cbc02ef76dc463d91a2d8c74af007c2f030a13e5b184a2834bb991f18f3a29c"
BASE_FILES = {
    "model.safetensors": "6fd4797bc397c3b8b55d6bb5740366b57e6a3ce91c04c77f22aafc0c128e6feb",
    "tokenizer.json": "a898ea75433890f6610f4e470b8ebeb0c21dce5c8dd61f892eb09eb5919d2e2c",
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def base_check(base):
    for file, expected in BASE_FILES.items():
        require(sha(base / file) == expected, "Unexpected pretrained file: " + file)


def selected_hash(ids):
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf8")).hexdigest()


# Language proxies affect training weights only. They are never used at inference.
alphabets = "Cyrillic Latin Han Arabic".split()
script_patterns = [regex.compile(r"\p{Script=" + s + "}+") for s in alphabets]
function_words = {
    "en": "the and of in to for that it with is on was as by from this are at have be but they which his she their",
    "de": "der die das den dem des und ein eine im ist für nicht sich mit auf zu von werden als auch war sind wir bei oder nach",
    "es": "el la los las que en es una un del por con para se como más al sus pero su también fue ha lo entre sobre muy",
    "pt": "o a os as que em uma um do da dos das no na por com para se como mais ao também não é sua seu são pelo pela",
    "fr": "le la les des du un une et dans sur pour au avec qui que est pas en ce aux son sa plus par mais il ont cette",
}
words = {lang: set(s.split()) for lang, s in function_words.items()}
lexical = re.compile(r"[^\W\d_]+")


def proxy(text, ns):
    count = sum(ns)
    if ns[0] > count / 2:
        return "Cyrillic"
    if ns[2] > count / 2:
        return "Han"
    if ns[3] > count / 2:
        return "Arabic"
    if ns[1] <= count / 2:
        return "unknown"
    tok = collections.Counter(lexical.findall(text.lower()))
    rank = sorted(((sum(tok[w] for w in ws), lang) for lang, ws in words.items()), reverse=True)
    if rank[0][0] < 8 or rank[0][0] - rank[1][0] < 4:
        return "unknown"
    return rank[0][1]


def lcs(a, b):
    # Bit-parallel longest common subsequence. A replacement counts as removal + insertion.
    if a == b:
        return len(a)
    masks = {}
    for i, w in enumerate(a):
        masks[w] = masks.get(w, 0) | (1 << i)
    s = 0
    for w in b:
        x = s | masks.get(w, 0)
        s = x & ~(x - ((s << 1) | 1))
    return s.bit_count()


RANDOM_SEED = 42
TRAIN_RATIO = 0.80
VALIDATION_RATIO = 0.10
INTERNAL_TEST_RATIO = 0.10


FIELD_LABELS = [
    ("human_written_text", 0),
    ("llm_generated_text", 1),
    ("llm_refined_text", 2),
]


def write_jsonl(data, selected_ids, output_path):
    selected_ids = set(selected_ids)
    seen_group_ids = set()
    label_counts = Counter()
    text_count = 0

    with output_path.open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as output_file:
        for group in data:
            group_id = group["group_id"]

            if group_id not in selected_ids:
                continue

            seen_group_ids.add(group_id)

            for field, label in FIELD_LABELS:
                output_record = {
                    "group_id": group_id,
                    "text": group[field],
                    "label": label,
                }

                output_file.write(
                    json.dumps(
                        output_record,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                )

                label_counts[label] += 1
                text_count += 1

    missing_ids = selected_ids - seen_group_ids

    if missing_ids:
        raise ValueError(f"{output_path.name} is missing {len(missing_ids)} group IDs")

    return {
        "group_count": len(seen_group_ids),
        "text_count": text_count,
        "label_counts": dict(sorted(label_counts.items())),
    }


def prepare_splits(path, work):
    require(sha(path) == TRAIN_SHA, "Use the unmodified official train.json")
    data = read(path)
    group_ids = [record["group_id"] for record in data]

    if len(group_ids) != len(set(group_ids)):
        raise ValueError("Duplicate group IDs in training data")

    # Sort before shuffling to reproduce the original split.
    shuffled_ids = sorted(group_ids)
    random_generator = random.Random(RANDOM_SEED)
    random_generator.shuffle(shuffled_ids)

    internal_test_count = int(len(shuffled_ids) * INTERNAL_TEST_RATIO)
    validation_count = int(len(shuffled_ids) * VALIDATION_RATIO)
    holdout_count = internal_test_count + validation_count

    # The first half of the reserved groups stays unused.
    # The second half provides validation data.
    internal_test_ids = sorted(shuffled_ids[:internal_test_count])
    validation_ids = sorted(shuffled_ids[internal_test_count:holdout_count])
    train_ids = sorted(shuffled_ids[holdout_count:])

    train_set = set(train_ids)
    validation_set = set(validation_ids)
    internal_test_set = set(internal_test_ids)

    all_sets = [train_set, validation_set, internal_test_set]

    for index, first_set in enumerate(all_sets):
        for second_set in all_sets[index + 1 :]:
            if first_set & second_set:
                raise ValueError("Overlapping data splits")

    if train_set | validation_set | internal_test_set != set(group_ids):
        raise ValueError("Missing group IDs after splitting")

    for name, keys in [("train", train_ids), ("validation", validation_ids)]:
        out = work / (name + ".jsonl")
        if not out.exists():
            write_jsonl(data, keys, out)
        require(sha(out) == SPLIT_SHA[name], f"Unexpected {name} content or order")
        print("PASS", name, len(keys) * 3, "texts")
    return load_records(work / "train.jsonl")


def training_weights(rows, base):
    from tokenizers import Tokenizer

    groups = {k: [] for k in ("Arabic", "Han", "de", "en", "fr", "pt")}
    clean = regex.compile(r"[\p{P}\s]+")
    train, data = {}, {}
    for i in range(0, len(rows), 3):
        human, refined = rows[i]["text"], rows[i + 2]["text"]
        k = rows[i]["group_id"]
        counts = [sum(map(len, pat.findall(human))) for pat in script_patterns]
        lang = proxy(human, counts)
        if lang not in groups:
            continue
        train[k] = {0: (i, human), 2: (i + 2, refined)}
        a, b = [clean.sub("", unicodedata.normalize("NFC", s)) for s in (human, refined)]
        data[k] = {
            "same_fold": a.casefold() == b.casefold(),
            "clean": 1 - 2 * lcs(a, b) / max(1, len(a) + len(b)),
        }
        groups[lang].append(k)
        if (i // 3 + 1) % 3000 == 0:
            print("Compared", i // 3 + 1, "training pairs")
    picks = []
    for keys in groups.values():
        q = np.percentile([data[k]["clean"] for k in keys], 10)
        picks.extend(k for k in keys if data[k]["clean"] <= q)
    picks.sort()
    path = base / "tokenizer.json"
    t = Tokenizer.from_file(str(path))
    t.enable_truncation(max_length=512, direction="right")
    t.no_padding()
    same = []
    no_content = []
    ids = []
    for k in picks:
        a, b = [t.encode(train[k][l][1]).ids for l in [0, 2]]
        if a == b:
            same.append(k)
        if data[k]["same_fold"]:
            no_content.append(k)
        if a != b and not data[k]["same_fold"]:
            ids.append(k)

    require(
        len(ids) == 1508
        and selected_hash(ids) == SELECTED_SHA
        and len(set(no_content + same)) == 29,
        "Training pair selection differs from the original run",
    )
    return {
        "weight_candidates": ids,
        "identical_input": same,
        "identical_after_clean_casefold": no_content,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=HERE / "train.json")
    parser.add_argument("--base", type=Path, help="Local copy of the pinned pretrained encoder")
    args = parser.parse_args()
    work = Path(os.environ.get("HEXATRACE_WORK", HERE / "work")).resolve()
    work.mkdir(parents=True, exist_ok=True)
    train = prepare_splits(args.train, work)
    base = (args.base or work / "base").resolve()
    if args.base is None:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=MODEL_ID,
            revision=REVISION,
            local_dir=base,
            allow_patterns=[
                *BASE_FILES,
                "config.json",
                "tokenizer_config.json",
                "sentencepiece.bpe.model",
            ],
            max_workers=2,
        )
    base_check(base)
    result = training_weights(train, base)
    for filename, obj in [("weights.json", result), ("base.json", dict(path=str(base)))]:
        p = work / filename
        if p.exists():
            require(read(p) == obj, "Existing preparation differs. Use a fresh work directory.")
        else:
            write_json(p, obj)
    print("PASS: 1508 training groups selected", work)


if __name__ == "__main__":
    main()
