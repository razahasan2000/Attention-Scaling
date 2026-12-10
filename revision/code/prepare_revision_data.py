"""WP7/WP8 data preparation for the revision experiments.

Builds (never overwriting existing files):
  1. agnews_stage1.npz  - Stage-1-scale AG News reconstruction data:
     train 10,000 (seeded RNG 42 permutation of the official train CSV),
     val 2,000 (next 2,000 of the same permutation), test 7,600 (fixed
     permutation of the official test CSV), seq 128, vocabulary built ONLY
     from the 10,000-example training subset (max_vocab 18,855, min_freq 2),
     replicating the original prepare.py protocol at Stage-1 scale.
  2. sst2_ind.npz - SST-2 independent-evaluation data (R1#4):
     train 2,000 (replica protocol, RNG 42), val 500 (from the train pool),
     evaluation = the official 872-example GLUE dev set split into two
     seeded halves evalA (436) / evalB (436); pre-registered test = evalA.

Both saved to $AS_PROC (default <repo-parent>/data/proc, override AS_LIVE_ROOT) with new names
so no existing artefact is modified.
"""
import csv
import json
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LIVE_ROOT = os.environ.get("AS_LIVE_ROOT", os.path.dirname(REPO))
sys.path.insert(0, os.path.join(LIVE_ROOT, "scripts", "experiments"))
from common import PROC_DIR, build_vocab, encode, tokenize_words

RAW = os.environ.get("AS_RAW", os.path.join(LIVE_ROOT, "data", "raw"))


def load_agnews_raw():
    def read(path):
        rows = []
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.reader(f):
                if len(r) >= 3:
                    rows.append((int(r[0]) - 1, r[1] + " " + r[2]))
        return rows
    return read(f"{RAW}/agnews_train.csv"), read(f"{RAW}/agnews_test.csv")


def prep_agnews_stage1():
    tr, te = load_agnews_raw()
    rng = np.random.RandomState(42)
    perm = rng.permutation(len(tr))
    train = [tr[i] for i in perm[:10000]]
    val = [tr[i] for i in perm[10000:12000]]
    te_perm = rng.permutation(len(te))
    test = [te[i] for i in te_perm[:7600]]
    vocab = build_vocab([tokenize_words(t) for _, t in train], max_vocab=18855, min_freq=2)
    out_train = [encode(tokenize_words(t), vocab, 128) for _, t in train]
    out_val = [encode(tokenize_words(t), vocab, 128) for _, t in val]
    out_test = [encode(tokenize_words(t), vocab, 128) for _, t in test]
    Xtr = np.array(out_train, dtype=np.int64); ytr = np.array([y for y, _ in train], dtype=np.int64)
    Xva = np.array(out_val, dtype=np.int64); yva = np.array([y for y, _ in val], dtype=np.int64)
    Xt = np.array(out_test, dtype=np.int64); yt = np.array([y for y, _ in test], dtype=np.int64)
    np.savez_compressed(f"{PROC_DIR}/agnews_stage1.npz", Xtr=Xtr, ytr=ytr, Xva=Xva,
                        yva=yva, Xt=Xt, yt=yt)
    meta = {"name": "agnews_stage1", "n_classes": 4, "vocab": len(vocab),
            "train": len(ytr), "val": len(yva), "test": len(yt), "seq": 128,
            "unk_rate_test": float((Xt == 1).mean())}
    with open(f"{PROC_DIR}/agnews_stage1.meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    print("agnews_stage1:", meta)


def load_sst2_raw():
    def read_tsv(path, labelled):
        rows = []
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                if labelled and len(r) >= 2 and r[0] != "sentence":
                    rows.append((int(r[1]), r[0]))
                elif not labelled and r[0] not in ("index", ""):
                    rows.append(r[1])
        return rows
    train = read_tsv(f"{RAW}/SST-2/train.tsv", True)
    dev = read_tsv(f"{RAW}/SST-2/dev.tsv", True)
    test_unlab = read_tsv(f"{RAW}/SST-2/test.tsv", False)
    return train, dev, test_unlab


def prep_sst2_ind():
    train_all, dev, _ = load_sst2_raw()
    assert len(dev) == 872, f"expected 872 dev rows, got {len(dev)}"
    rng = np.random.RandomState(42)
    perm = rng.permutation(len(train_all))
    train = [train_all[i] for i in perm[:2000]]
    # val 500 drawn from the SAME pool but disjoint (replica protocol)
    val = [train_all[i] for i in perm[2000:2500]]
    rng2 = np.random.RandomState(42)
    dperm = rng2.permutation(len(dev))
    evalA = [dev[i] for i in dperm[:436]]          # pre-registered test
    evalB = [dev[i] for i in dperm[436:]]          # held-out second half
    vocab = build_vocab([tokenize_words(t) for _, t in train], max_vocab=8000, min_freq=2)
    Xtr = np.array([encode(tokenize_words(t), vocab, 64) for _, t in train], dtype=np.int64)
    ytr = np.array([y for y, _ in train], dtype=np.int64)
    Xva = np.array([encode(tokenize_words(t), vocab, 64) for _, t in val], dtype=np.int64)
    yva = np.array([y for y, _ in val], dtype=np.int64)
    Xa = np.array([encode(tokenize_words(t), vocab, 64) for _, t in evalA], dtype=np.int64)
    ya = np.array([y for y, _ in evalA], dtype=np.int64)
    Xb = np.array([encode(tokenize_words(t), vocab, 64) for _, t in evalB], dtype=np.int64)
    yb = np.array([y for y, _ in evalB], dtype=np.int64)
    np.savez_compressed(f"{PROC_DIR}/sst2_ind.npz", Xtr=Xtr, ytr=ytr, Xva=Xva,
                        yva=yva, Xa=Xa, ya=ya, Xb=Xb, yb=yb)
    meta = {"name": "sst2_ind", "n_classes": 2, "vocab": len(vocab),
            "train": len(ytr), "val": len(yva), "evalA": len(ya), "evalB": len(yb),
            "seq": 64,
            "provenance": ("official GLUE SST-2 train (67,349) subsample; dev 872 "
                           "split 436/436 by seeded permutation; official test "
                           "partition is unlabelled and NOT used")}
    with open(f"{PROC_DIR}/sst2_ind.meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    print("sst2_ind:", meta)


if __name__ == "__main__":
    prep_agnews_stage1()
    prep_sst2_ind()
