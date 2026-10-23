"""Offline golden driver for sweep/embed.py (amendment A4): a tiny BERT and a word-level tokenizer built in-process
(fixed seeds), with load_model patched out, so nothing touches the network.

Covers prepare_tokenizer (pad present; pad = eos), masked_mean, embed_smiles (with and without bos_id),
validate_embeddings (pass and its three errors), batch_invariance / choose_batch_size (normal and fallback),
embed_encoder end to end (parquet + sidecar dict, checkpoint_param_count on real safetensors), and the
label-table sha256 mismatch error.

Usage: python embed_offline.py --tree T --out O --work W
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ALPHABET = ("C", "O", "N", "c", "1", "(", ")", "=")


def smiles_list():
    out = []
    for i in range(1, 9):
        for tail in ("", "O", "N", "C(=O)O", "c1ccccc1"):
            out.append("C" * i + tail)
    return out[:40]


def make_tokenizer(with_pad: bool):
    from tokenizers import Tokenizer, pre_tokenizers, processors
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast
    specials = ["[UNK]", "[CLS]", "[SEP]"] + (["[PAD]"] if with_pad else [])
    vocab = {t: i for i, t in enumerate(specials + list(ALPHABET))}
    tk = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    tk.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]",
                                                      special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])])
    kw = {"pad_token": "[PAD]"} if with_pad else {}
    return PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", cls_token="[CLS]", sep_token="[SEP]",
                                   eos_token="[SEP]", **kw), vocab


def make_model(vocab_size: int, seed: int, snap: Path):
    import torch
    from transformers import BertConfig, BertModel
    torch.manual_seed(seed)
    cfg = BertConfig(vocab_size=vocab_size, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                     intermediate_size=32, max_position_embeddings=64)
    model = BertModel(cfg).float().eval()
    snap.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(snap))
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True); ap.add_argument("--out", required=True); ap.add_argument("--work", required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.tree) / "curvature-experiment"))
    import pandas as pd
    import torch
    import yaml
    from sweep import embed
    from sweep.manifest import load_manifest
    out, work = Path(a.out), Path(a.work)
    (out / "inputs").mkdir(parents=True, exist_ok=True)
    smiles = smiles_list()
    table = out / "inputs" / "molecules.parquet"
    pd.DataFrame({"qm9_index": np.arange(1, len(smiles) + 1), "smiles_canonical": smiles}).to_parquet(table, index=False)
    sha = hashlib.sha256(table.read_bytes()).hexdigest()

    def manifest(path: Path, table_sha: str) -> Path:
        src = {"repo": "toy", "snapshot": "toy", "n_rows": len(smiles), "label_table": str(table),
               "label_table_sha256": table_sha, "labels": ["gap"], "label_map": "identity", "expected_rows": len(smiles),
               "encoders": [{"name": n, "family": "Toy", "dim": 16, "params": 1, "params_source": "test", "in_paper": False,
                             "parquet_file": f"molecules/{n}.parquet", "column": f"{n}_molecules", "hf_id": f"toy/{n}",
                             "revision": "0" * 40} for n in ("toy_a", "toy_b")]}
        path.write_text(yaml.safe_dump(src, sort_keys=False))
        return path

    m = load_manifest(manifest(out / "inputs" / "molecules.yaml", sha))
    models = {}
    for name, with_pad, seed in (("toy_a", True, 0), ("toy_b", False, 1)):
        tok, vocab = make_tokenizer(with_pad)
        models[name] = (work / f"snap_{name}", tok, make_model(len(vocab), seed, work / f"snap_{name}"), vocab)
    embed.load_model = lambda enc, cache_dir, device: models[enc.name][:3]
    embed.PREPEND_BOS = {"toy_b": models["toy_b"][3]["[CLS]"]}
    res = {}
    for enc in m.encoders:
        side = embed.embed_encoder(enc, m, out / "hf", work / f"hfcache_{enc.name}", 8, "cpu")
        res[f"sidecar_{enc.name}"] = side
    # function-level branches
    h = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4) / 7.0
    mask = torch.tensor([[1, 1, 0], [1, 0, 0]])
    res["masked_mean"] = embed.masked_mean(h, mask).tolist()
    _, tok_a, model_a = models["toy_a"][:3]
    short, long = min(smiles, key=len), max(smiles, key=len)
    res["choose_batch_size"] = list(embed.choose_batch_size(model_a, tok_a, short, long, 8, "cpu"))
    real_inv = embed.batch_invariance                     # the tiny model is exactly batch invariant (0.0), so
    for label, seq in (("fallback", [1.0, 0.0]), ("fails_at_1", [1.0, 1.0])):   # the two other branches are driven
        vals = iter(seq)                                  # by a stub of the measured differences
        embed.batch_invariance = lambda *args, _v=vals: next(_v)
        try:
            res[f"choose_batch_size_{label}"] = list(embed.choose_batch_size(model_a, tok_a, short, long, 8, "cpu"))
        except SystemExit as e:
            res[f"choose_batch_size_{label}"] = str(e)
    embed.batch_invariance = real_inv
    E = np.ones((3, 4), dtype=np.float32)
    errors = {}
    for label, arr, n, d in (("shape", E, 3, 5), ("nonfinite", np.where(np.eye(3, 4) > 0, np.nan, E).astype(np.float32), 3, 4),
                             ("zero", np.vstack([E[:2], np.zeros((1, 4), np.float32)]), 3, 4), ("ok", E, 3, 4)):
        try:
            embed.validate_embeddings(arr, n, d)
            errors[label] = None
        except ValueError as e:
            errors[label] = str(e)
    res["validate_embeddings"] = errors
    bad = load_manifest(manifest(out / "inputs" / "molecules_badsha.yaml", "0" * 64))
    try:
        embed.embed_encoder(bad.encoders[0], bad, out / "hf_bad", work / "hfcache_bad", 8, "cpu")
        res["label_table_sha_mismatch"] = None
    except SystemExit as e:
        res["label_table_sha_mismatch"] = str(e)
    (out / "embed_driver.json").write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print("EMBED_DRIVER_DONE")


if __name__ == "__main__":
    main()
