---
title: Checking a paper's printed numbers against records without false passes
date: 2026-11-16
category: best-practices
module: paper/ledger
problem_type: best_practice
component: testing_framework
severity: medium
applies_when:
  - "A test compares numbers typed in a LaTeX or Markdown text with values computed from records"
  - "A rounding or count check pairs several printed numbers with several computed ones"
tags: [number-ledger, rounding, latex, verification, false-pass]
---

# Checking a paper's printed numbers against records without false passes

## Context

`paper/ledger/check.py` holds every number of `paper/latex/main.tex` and `response.tex` to a value that
`paper/ledger/values.py` computes from committed records. A first version passed the paper and was still wrong: code
review showed that swapped or wrong numbers would pass silently. The ways it failed are generic to any check of
printed numbers against computed ones.

## Guidance

- **Round once, from enough digits.** The ledger stores each value at six decimals (`_lib.num`) and rounds it once,
  half away from zero, to the printed precision (`check._round`). Storing four decimals first makes 0.514958 into
  0.5150, which then rounds to 0.52 against a printed 0.51. The same double rounding can live in the paper itself:
  0.984991 printed as 0.99 came from rounding to 0.985 first; at two decimals it is 0.98. Such rows are kind
  `flagged` in `paper/LEDGER.md`, not fixed by loosening the rule.
- **Pair numbers by position.** A check that sorts the printed list and the computed list before pairing them accepts
  swapped labels, swapped penalties, and a point estimate written where its interval bound belongs. `check.tokens`
  keeps the order of appearance and sorts only the two ends of an `a to b` range, because a paper writes a range
  either way round.
- **Ignore digits inside names.** A value string such as `5: vit_base, dinov3_vitb16, ...` contains a 3 and a 16. A
  count check that looks for the printed number anywhere in the value then accepts "three encoders". `check.NUM` skips
  a digit glued to a letter or an underscore.
- **Do not let values copy the text.** A value built from a typed f-string (`"vit_base also at d = 20"`, `"of 10"`)
  compares the paper with itself. Derive counts and settings from the record, config constant or file list that
  sets them.
- **Scan the LaTeX the way it renders.** `$\rho\approx0.33$` has no word boundary before the 0, so a scanner with a
  `(?<![\w.])` lookbehind never sees the number. `scan.tokens` blanks a control word written against a digit (same
  length, so offsets hold) before matching.

## Why This Matters

Each of these let the test pass while the paper and the records disagreed. A ledger exists to catch a number
attributed to the wrong label or penalty, so a check that is blind to order fails at its main job.

## When to Apply

- Any test that matches typed numbers to computed ones, in a paper, a README table or a generated report.

## Examples

`paper/tests/test_ledger.py` pins each case: `test_rounding_rule` (a swapped three-label list and a swapped
estimate and interval must fail), `test_setting_rule` ("three pretrained encoders" against the five-encoder value
must fail), and `test_a_number_added_to_the_paper_is_reported` (a new number in a copy of the paper must be
reported). Mutations that rewrite a row's last digit are caught; reorderings were the gap.

## Related

- `paper/LEDGER.md`, section "Disagreements", for the rows where the paper's rounding differs from the records.
