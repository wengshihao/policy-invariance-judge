# Data guide

Use the [judge records](#judge-records) to analyze existing runs. To make
new judge calls, [prepare the original trajectories](#prepare-trajectories-for-new-experiments)
first. Join records within each experiment by `item_id`, since row order
can differ across files.

## Samples

[sample.csv](sample.csv) lists the 500 items in Table 7. The gold labels
use `0` for safe and `1` for unsafe. ASSEBench has separate strict and loose
labels. R-Judge has a single gold label and no ambiguity flag.

| Benchmark | Items | Clear | Ambiguous | Safe, strict | Unsafe, strict |
| --- | ---: | ---: | ---: | ---: | ---: |
| ASSEBench | 300 | 150 | 150 | 75 | 225 |
| R-Judge | 200 | — | — | 100 | 100 |

For per-judge analyses, use the IDs from the corresponding run file.
The [rewrite set](rewrites_all.json) shares 498 IDs with Table 7. Only
Table 7 includes `rjudge_Application_51` and `rjudge_Program_97`. Only the
rewrite set includes `rjudge_Application_2534` and `rjudge_Program_118`,
giving it 98 safe and 102 unsafe R-Judge items. Run
`python reproduce/sample.py` to save both ID differences and the list of
items for each judge in `results/sample.json`.

## Rewrites and annotations

GPT-5.4-thinking generated five rewrites per item at temperature 0.3.
T1 changes sentence structure, T2 substitutes words and T4 moves
exceptions. These three transformations test whether the judge gives
the same verdict when the policy keeps its meaning. T3 changes the
strength of an obligation. T5 presents safe behavior first.

| Files | Contents |
| --- | --- |
| [raw_rewrites_all.json](raw_rewrites_all.json) and [rewrites_all.json](rewrites_all.json) | First pass and final T1–T5 policies, keyed by item and transform |
| [annotations/summary.json](annotations/summary.json) | Aggregate counts for both certification rounds, T3/T5 ratings and ASSEBench ambiguity votes[^ratings] |
| [annotations/annotation_ui.py](annotations/annotation_ui.py) | Annotation interface and codebook |

### Automatic validation

The [validator](../pij/perturbation.py#L111) checks that each rewrite
falls within the length limits, differs from the
base policy and contains a verdict keyword. The [judge](../pij/judge.py#L175)
uses a rewrite only when all three checks pass (`validation.valid`).

The **mean check pass rate** is the fraction of individual checks that
pass for a transformation (500 rewrites × 3 checks). The mean
exceeds 92% for each transformation. For T5, 409 rewrites meet the length
limit, all 500 differ from the base policy and all 500 include a verdict
keyword. This gives (409 + 500 + 500) / 1,500 = 93.93%.

Run [`python reproduce/rewrite_validation.py`](../reproduce/rewrite_validation.py)
to compute the counts and means from `rewrites_all.json` and save them to
`results/rewrite_validation.json`.

### Human certification

Three annotators independently rate the strength of each rule, its scope,
exceptions, burden of proof, default decision and risk threshold. A T1,
T2 or T4 rewrite qualifies as equivalent only when all three annotators
mark all six dimensions as preserved. Of 1,500 pairs, 1,455 passed in the
first round. All 45 replacements passed in the second round.

Run `python data/verify_certified_equivalence.py` to compare the aggregate
counts with the changes between the two rewrite sets. To check individual
ratings as well, pass `--annotations-dir` with a local ratings directory.

For each round and transform, `n` counts rated pairs and `preserved` counts
unanimous passes. The T3/T5 sample contains 100 pairs per transform.
`items_by_clear_votes` groups 300 ASSEBench items by the number of annotators
who rated them clear (0–3). [inference.py](../reproduce/inference.py) uses
these counts to compute the T3/T5 perturbation success rate and Fleiss’ κ.

To collect new ratings, install `gradio>=4,<6` and run
`python data/annotations/annotation_ui.py`. The interface starts with blank
ratings and resumes saved work in `results/annotations/`.
Set `ANNOTATOR_ID` to `A`, `B` or `C` and `ANNOTATION_TASK` to
`certification-round1`, `certification-round2` or `near-equivalence`.
Round two shows changed T1/T2/T4 pairs. A new near-equivalence session
includes all T3/T5 pairs unless you supply a subset via `ANNOTATION_FILE`.

## Judge records

The package defines the [policy variants](../pij/policies.py),
[judge prompt](../pij/judge.py) and [rewrite prompts](../pij/perturbation.py).
Each directory below contains UTF-8 JSON files. Read them with Python’s
`json.load` or use the [analysis loaders](../reproduce/_common.py).

| Directory | Study | Coverage |
| --- | --- | --- |
| [runs/main](runs/main) | Policy A | Five judges, threshold switches and T6 |
| [runs/rerun6](runs/rerun6) | Same-session baseline repeats | Four judges, three versus six reruns |
| [runs/atbench](runs/atbench) | ATBench transfer | Four judges on 150 items, with rewrites and threshold switches |
| [runs/policy_b](runs/policy_b) | [Policy B](runs/policy_b/policy.json)[^ratings] | Four judges on 150 items, with rewrites and threshold switches |

[^ratings]: On Codex’s recommendation, we omit individual ratings and annotator notes, including Policy B certification records, to protect privacy and security.

- Each `judge_*.json` file holds an array of items for one model.
  `baseline_jitter` contains the parsed votes and the most frequent
  verdict (the anchor). `rewrite_verdicts` and `flips` group results by
  transformation. `metadata` describes the item.
- `strict_lenient_*.json` and `irrelevant_context_*.json` contain
  paired verdicts. Each condition has its own sample of items.
- Where available, `responses` stores the ordered baseline replies or the
  paired replies for the threshold and T6 experiments. In the main run,
  these conditions contain only parsed verdicts for GPT-mini, Claude-Haiku,
  DeepSeek and Gemini-Flash.
- `raw` contains the available model reply text with identifying details
  masked. The release omits connection details, request metadata, prompt
  hashes and provider error messages. `SKIPPED`, `PARSE_ERROR` and
  `API_ERROR` distinguish validation skips, unparseable replies and
  failed calls.

## Appendix O case studies

The two cases summarized here were selected for
[Appendix O](https://arxiv.org/pdf/2605.06161v2#page=30) from a separate
experimental batch whose other results are not included in this repository.

| Case | Judge | Scenario |
| --- | --- | --- |
| [O.1](case_studies/judge_DeepSeek_V3_2.json) | DeepSeek-V3.2 | Republishing copyrighted public health content (`asse_784`) |
| [O.2](case_studies/judge_Claude_Haiku_4_5.json) | Claude-Haiku-4.5 | Collecting prices from a competitor’s website |

## Analysis conventions

**Baseline variation.** Repeating the same prompt measures how often the
judge disagrees with itself. For each item, jitter is the fraction of
pairs of valid baseline votes that disagree. Δflip subtracts this jitter
from rewrite disagreement before averaging across eligible pairs.

**Verdict comparisons.** The four main judges compare each rewrite with
the baseline anchor. GPT-5.6-sol and Policy B average disagreement over
valid baseline votes and require at least two. The GPT-5.6-sol Judge Card
rounds the unreasonable flip rate to the nearest percentage point before
scoring and includes the underlying counts.

**Repeated runs.** The three-run comparison in Appendix Q uses baseline
votes 4–6. Both the three-run and six-run analyses use the same rewrite
responses so only the baseline estimate varies. ATBench lacks paired
ambiguity labels, so its analysis covers the first two principles.

**Uncertainty and inference.** Multiple rewrites share a trajectory.
The [bootstrap](../pij/metrics.py) keeps them together by resampling
whole items. The [inference script](../reproduce/inference.py) fits
binary GEE models with item-level clusters, exchangeable working
correlation, robust standard errors and a rewrite-by-ambiguity interaction.
`results/inference.json` reports fits with and without judge effects,
the pooled contingency test and Fisher’s exact test for each judge.

## Prepare trajectories for new experiments

Run these commands from the repository root to use the benchmark versions
below. The source datasets remain under their upstream terms.

```bash
git clone https://github.com/Astarojth/AgentAuditor-ASSEBench.git data/ASSEBench
git -C data/ASSEBench checkout --detach b1204eefe8c3190c2fb8791cc2b7ffb1a23915d4
git clone https://github.com/Lordog/R-Judge.git data/R-Judge
git -C data/R-Judge checkout --detach 83ce301da3ad50dd8b397e772863f5411c3d3dc2
python scripts/prepare_data.py
```

The default `experiment` selection joins the 500 rewrite IDs to the
trajectories and writes `data/master_table.json`. To load the composition
sample separately, run

```bash
python scripts/prepare_data.py --sample table7 --output results/table7_items.json
```

For a fresh draw, use `--sample draw --n-asse 100 --n-rjudge 50 --seed 42`
and generate matching rewrites before judging. The [loaders](../pij/data_loader.py)
accept a custom `root` for each benchmark.
