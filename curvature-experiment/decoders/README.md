# curvature-experiment/decoders/

The two decoder state dicts the replication notebooks read. Check them with `sha256sum -c SHA256SUMS` from this
folder.

| File | What it is | Read by |
|---|---|---|
| `decoder_d16_seed0.pt` | ViT-B, the seed-0 d = 16 plain auto-encoder with the sphere-projected decoder (the paper's instrument), refitted on a CPU workstation with the repository's production call `fit_decoder(X, 16, 768, 600, ae=AEConfig(), split=SplitConfig(), projection="sphere")`. The planted-k and stage R1 pre-registrations name this file by its sha256 | notebooks 10.3, 10.4 and 10.7 (`PLANTED_K_DECODER` overrides the path); `--decoder-weights` of `planted-k`, `real-r1`, `local-probes` |
| `decoder_molformer_xl_d16_seed0.pt` | MoLFormer-XL on QM9, the same instrument at d = 16, fitted on CPU by `python -m curvyprobes decoder-fit --encoder molformer_xl --d 16`; its fit record is `../results/qm9-local-probes/records/decoder_fit_molformer_xl_d16_seed0.jsonl` (`decoder_sha256`) | notebook 10.6 (`QM9_DECODER` overrides the path) |

The notebooks check each decoder against the committed records (the in-sphere spectra at the anchors, and the gate
sums) before they recompute anything, so a decoder refitted on other hardware is not expected to pass those checks
to the printed tolerance. Use these files to replicate the records' numbers.
