"""Report coverage and visible interval agreement against frozen reference panels."""

import argparse
import json
from pathlib import Path

from genedetect.data import Corpus
from genedetect.engine import init, read_checkpoint, settings
from genedetect.evaluation import evaluate, summary, write_report
from scripts.fetch_model import fetch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint")
    source.add_argument(
        "--baseline-cds", action="store_true", help="Use the original CDS readouts with the same decoder"
    )
    p.add_argument("--config", default="configs/v1.json", help="Configuration for the CDS baseline")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", default="data/v1")
    p.add_argument("--base")
    p.add_argument("--device", default="cpu")
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument(
        "--legacy-test", action="store_true", help="Explicitly reproduce v1 COMPASS diagnostics"
    )
    p.add_argument("--panels", nargs="+", choices=("full", "random", "intact", "partial", "monitor"))
    p.add_argument("--limit", type=int)
    p.add_argument("--refine", type=int, help="Optional max outward CDS adjustment in bases")
    a = p.parse_args()
    if a.legacy_test and a.split != "test":
        p.error("--legacy-test requires --split test")
    if a.split == "test" and not a.legacy_test:
        if a.panels or a.limit is not None or a.refine is not None or a.config != "configs/v1.json":
            p.error(
                "The fixed test protocol has no subsets or tuning. Use --legacy-test for v1 diagnostics."
            )
        from scripts.benchmark import run

        run(
            a.out,
            checkpoint=Path(a.checkpoint) if a.checkpoint else None,
            baseline=a.baseline_cds,
            device=a.device,
            data=a.data,
            base=a.base,
        )
        return
    corpus = Corpus(a.data)
    if a.baseline_cds:
        cfg = settings(a.config)
        cfg.update(base=a.base or cfg["base"], tasks=["CDS"], unfreeze=0)
        fetch(Path(cfg["base"]), check=True)
        model = init(cfg, a.device)
        step = 0
    else:
        model, record = read_checkpoint(a.checkpoint, a.device, corpus=corpus, base=a.base)
        cfg, step = record["cfg"], record["step"]
        del record
    if a.refine is not None:
        cfg["refine"] = a.refine
    panels = a.panels or (["monitor"] if a.split == "val" else ["full", "random", "intact", "partial"])
    result = evaluate(model, corpus, cfg, a.device, a.split, panels, a.limit)
    result.update(
        corpus=corpus.digest,
        checkpoint=a.checkpoint or "original-CDS-weights",
        step=step,
        config=cfg,
        limit=a.limit,
    )
    write_report(a.out, result)
    print(
        json.dumps(dict(records=result["records"], output=str(a.out), **summary(result, cfg["tasks"])))
    )


if __name__ == "__main__":
    main()
