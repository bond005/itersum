"""Compute layer scores / Рассчитать оценки по слоям.

Example / пример: python scripts/h9_public_scores.py ru_long en_long
"""

import argparse
import gc
from pathlib import Path

import pandas as pd

ROOT = Path("data/h9-dataset/bertscore-text-pairs")
KEY = ["doc_id", "cand_id"]
PARAMS = ["model", "layer", "limit"]
BASELINES = {
    "mbert": ("bert-base-multilingual-cased", "3f076fdb1ab68d5b2880cb87a0886f315b8146f8", 9),
    "xlmr": ("FacebookAI/xlm-roberta-base", "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089", 6),
    "mnli": ("FacebookAI/roberta-large-mnli", "2a8f12d27941090092df78e4ba6f0928eb5eac98", 19),
    "rosberta": ("ai-forever/ru-en-RoSBERTa", "89fb1651989adbb1cfcfdedafd7d102951ad0555", 20),
}


def limits(name):
    """Supported contexts / Допустимые размеры контекста."""
    return (512,) if name in BASELINES else (512, 8192)


def primary(config):
    """Native context only / Только штатный контекст."""
    return config[2] == max(limits(config[0]))


def _load_baseline(name):
    import torch
    from transformers import AutoModel, AutoTokenizer

    from itersum.evaluation.gte import GteEncoderConfig, WindowedEncoder

    model, revision, layer = BASELINES[name]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return WindowedEncoder(
        AutoModel.from_pretrained(model, revision=revision).eval().to(device),
        AutoTokenizer.from_pretrained(model, revision=revision),
        GteEncoderConfig(layer=layer, revision=revision, device=device),
    )


def credit(target, scores):
    """Unique judge winner, fractional metric ties / Доля при ничьей метрики."""
    if target.count(max(target)) != 1:
        return None
    return int(scores[target.index(max(target))] == max(scores)) / scores.count(max(scores))


def select(scores, target):
    """Maximize selection Pearson / Максимум корреляции на выборке подбора."""
    if not scores.index.equals(target.index) or scores.isna().any().any() or target.isna().any():
        raise ValueError("incomplete coverage")
    return scores.corrwith(target).dropna().idxmax()


def _measure(rows, encoder, model, config):
    import torch

    from itersum.evaluation.windows import (
        _chunk_spans,
        _dedup_provenance,
        _side_plan,
        safe_token_ids,
        windowed_gte_match,
    )

    def encode(ids, limit):
        size = limit - encoder.special_token_count
        spans = _chunk_spans(len(ids), size, size - 50)
        chunks, plan = _side_plan(ids, spans, _dedup_provenance(len(ids), spans), encoder.tokenizer)
        layers = encoder.encode_ids_layers(chunks)
        i, j = zip(*plan, strict=True)
        return [
            torch.nn.functional.normalize(x[list(i), list(j)].float(), dim=-1) for x in layers[1:]
        ]

    output = []
    with torch.inference_mode():
        for index, row in enumerate(rows.itertuples()):
            if index % 50 == 0:
                print(config, model, index, "/", len(rows), flush=True)
            ids = [
                list(safe_token_ids(encoder.tokenizer, s)) for s in (row.candidate, row.reference)
            ]
            length = max(map(len, ids)) + encoder.special_token_count
            if length > 8192 or not all(ids):
                raise ValueError(f"invalid length for {row.doc_id}")
            for limit in limits(model):
                if limit == 512 or length > 512:
                    values = []
                    for a, b in zip(*(encode(side, limit) for side in ids), strict=True):
                        similarity = a @ b.T
                        p = similarity.max(1).values[1:-1].mean()
                        r = similarity.max(0).values[1:-1].mean()
                        values.append((2 * p * r / (p + r)).item())
                if index == 0:
                    check = windowed_gte_match(row.candidate, row.reference, encoder, limit)[2]
                    if abs(check - values[encoder.config.layer - 1]) > 1e-4:
                        raise ValueError("mismatch with single-layer implementation")
                for layer, value in enumerate(values, 1):
                    output.append((row.doc_id, row.cand_id, model, layer, limit, value))
    return output


def _report(config, rows, table):
    wide = table.pivot(index=KEY, columns=PARAMS, values="f1")
    target = rows.set_index(KEY)
    label = "quality" if "quality" in target else "q_mistral"
    dev = target.loc[target.split == "selection", label]
    test = target.loc[target.split == "holdout", label]
    expected = 120 if any(k[0] in BASELINES for k in wide.columns) else 72
    if len(wide.columns) != expected or len(wide) != len(target) or wide.isna().any().any():
        raise ValueError("incomplete scores")
    for name in wide.columns.levels[0]:
        scores = wide.loc[dev.index, [k for k in wide.columns if k[0] == name and primary(k)]]
        winner = select(scores, dev)
        prediction = wide.loc[test.index, winner]
        groups = []
        if config.endswith("_mtrag"):
            for _, group in test.groupby(level="doc_id"):
                c = credit(group.tolist(), prediction.loc[group.index].tolist())
                if c is not None:
                    groups.append(c)
        print(
            config,
            winner,
            "dev/test",
            round(scores[winner].corr(dev), 4),
            round(prediction.corr(test), 4),
            "hits",
            sum(groups),
            len(groups),
            flush=True,
        )


def extend(root, configs):
    """Add baseline scores and fresh pairs / Рассчитать базовые модели и новые пары."""
    import torch

    from itersum.evaluation.gte import load_bge_encoder, load_gte_encoder

    fresh = pd.read_json(root / "new.jsonl", lines=True)
    for name in [*BASELINES, "gte", "bge"]:
        encoder = None
        for config in configs:
            if name in ("mnli", "rosberta") and not config.startswith(
                "en" if name == "mnli" else "ru"
            ):
                continue
            path = root / f"{config}-{name}.csv"
            if path.exists():
                continue
            old = pd.concat([pd.read_parquet(p) for p in sorted((ROOT / config).glob("*.parquet"))])
            rows = old if name in BASELINES else old.iloc[:0]
            if config.endswith("_long"):
                extra = fresh[fresh.lang == config[:2]]
                rows = pd.concat([rows[~rows.doc_id.isin(extra.doc_id)], extra])
            if rows.empty:
                continue
            if encoder is None:
                encoder = (
                    _load_baseline(name)
                    if name in BASELINES
                    else (load_gte_encoder if name == "gte" else load_bge_encoder)(layer=1)
                )
            values = _measure(rows, encoder, name, config)
            pd.DataFrame(values, columns=KEY + PARAMS + ["f1"]).to_csv(
                path, index=False, float_format="%.9g"
            )
        del encoder
        gc.collect()
        torch.cuda.empty_cache()


def combine(root, configs):
    """Join cached sweeps / Соединить результаты перебора слоёв."""
    for config in configs:
        path = ROOT / f"{config}_scores.csv"
        original = pd.read_csv(path)
        parts = [original[original.model.isin(["gte", "bge"])]]
        parts.extend(pd.read_csv(p) for p in sorted(root.glob(f"{config}-*.csv")))
        scores = pd.concat(parts).drop_duplicates(KEY + PARAMS, keep="last")
        rows = pd.concat(
            [
                pd.read_parquet(p).assign(split=p.name.split("-")[0])
                for p in (ROOT / config).glob("*.parquet")
            ]
        )
        if len(scores) != len(rows) * 120:
            raise ValueError(f"incomplete {config}")
        _report(config, rows, scores)
        scores.sort_values(KEY + PARAMS).to_csv(path, index=False, float_format="%.9g")


def main():
    """Export matched F1 tables / Сохранить таблицы F1 на одних и тех же парах."""
    parser = argparse.ArgumentParser()
    parser.add_argument("configs", nargs="+")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--extend", type=Path)
    parser.add_argument("--combine", type=Path)
    args = parser.parse_args()
    if args.combine:
        combine(args.combine, args.configs)
        return
    if args.extend:
        extend(args.extend, args.configs)
        return
    rows = {
        c: pd.concat(
            [
                pd.read_parquet(p).assign(split=p.name.split("-")[0])
                for p in sorted((ROOT / c).glob("*.parquet"))
            ]
        )
        for c in args.configs
    }
    if not args.report_only:
        import torch

        from itersum.evaluation.gte import load_bge_encoder, load_gte_encoder

        records = {c: [] for c in rows}
        for name in ("gte", "bge", *BASELINES):
            encoder = None
            for config, frame in rows.items():
                if name in ("mnli", "rosberta") and not config.startswith(
                    "en" if name == "mnli" else "ru"
                ):
                    continue
                if encoder is None:
                    encoder = (
                        _load_baseline(name)
                        if name in BASELINES
                        else (load_gte_encoder if name == "gte" else load_bge_encoder)(layer=1)
                    )
                records[config].extend(_measure(frame, encoder, name, config))
            del encoder
            gc.collect()
            torch.cuda.empty_cache()
        for config, values in records.items():
            pd.DataFrame(values, columns=KEY + PARAMS + ["f1"]).to_csv(
                ROOT / f"{config}_scores.csv", index=False, float_format="%.9g"
            )
    for config, frame in rows.items():
        _report(config, frame, pd.read_csv(ROOT / f"{config}_scores.csv"))


if __name__ == "__main__":
    main()
