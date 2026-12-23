#!/usr/bin/env python3
"""Run the full experiment and write byte-stable eval_report.json.

Sorted keys, rounded floats, no timestamps: the file is identical
(md5-for-md5) across repeated runs on the same machine.
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from train import run_experiment


def main():
    report = run_experiment()
    out = pathlib.Path(__file__).parent / "eval_report.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
    print(f"floor ppl   = {report['floor_perplexity']}")
    print(f"unigram ppl = {report['unigram_val_perplexity']}")
    print(f"bigram ppl  = {report['bigram_val_perplexity']}")
    print(f"model val ppl = {report['main_model']['val_perplexity']} "
          f"(train {report['main_model']['train_perplexity']})")
    for key, row in sorted(report["ablation"].items()):
        print(f"ablation {key}: train {row['train_perplexity']}  val {row['val_perplexity']}")
    print(f"checks: {report['checks']}")
    assert all(report["checks"].values()), "a headline check failed"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
