# Research log

Newest first. One entry per working session, however short. Entries are not edited after the fact;
corrections go in a later entry.

The point of this file is the parts that do not make it into a paper: what broke, what was tried and
abandoned, how long things actually took, and what was misunderstood at the time. A reader should be
able to reconstruct the reasoning, including the wrong turns.

**Format.** Each entry: what I set out to do, what happened, what I learned, what is next. Name the
commit, script or finding where there is one. Record dead ends — they are the most useful part of a
log and the first thing people omit.

---

## 2026-12-10 — Gate 0 PASSED (GPU `generate` stage on Kaggle T4 x2)

**Goal.** Run `scripts/00_verify_reproduction.py --stages generate` on a CUDA GPU via `notebooks/gate0_kaggle_generate.ipynb` to complete Gate 0.

**Done.**
- Ran all 4 Gate 0 stages at revision `6212145e0131d3744171739ea5232afc6aaa7c76` on Kaggle (`Tesla T4` x2, Python 3.13.16, numpy 2.1.3). Record saved to `results/gate0/generate.json` (`passed: true`, `failures: []`, UTC `2026-12-10T00:16:34+00:00`).
- **panobinostat_tahoe** (5 seeds, `20261208`–`20261212`): all 5 samples emitted exactly `4,096` signed genes (`2,048` up, `2,048` down, `0` unsigned tokens), hitting the `8,192`-token cap. Top genes match expected HDAC-inhibitor/chaperone response (`+HSPA5`, `+HSP90B1`, `+HSP90AA1`, `-MDM2`, `-SMAD3`, `-SERPINE1`).
- **myc_knockdown_k562** (5 seeds, `20261208`–`20261212`): stopped naturally via EOS with `747`, `622`, `529`, `283`, and `941` signed genes (`0` unsigned tokens across all seeds). Top genes match K562 erythroid differentiation (`+HBZ`, `+HBG1`, `+HBG2`, `+BLVRB`, `+ALAS2`, `+GYPB`) and MYC-target suppression (`-NOLC1`, `-PAICS`, `-C1QBP`, `-NOP16`, `-VIM`).
- Verified exact public cohort accessions and updated `config.py` and `PREREGISTRATION.md`:
  - Primary African cohort: Burkina Faso Malaria PBMCs (`PMC11947175`, GEO `GSE273781` & `GSE273785`, Zenodo `10.5281/zenodo.14719257`, 126 children, 10x Chromium 3').
  - Primary Western baseline: OneK1K (CZ CELLxGENE `dde06e0f-ab3b-46be-96a2-a8082383c4a1`, 982 European donors, 10x Chromium 3').
  - Primary platform-matched CellGemma decoder: `dong` (Dryad `10.5061/dryad.4xgxd25g1`, 10x Chromium). `parse` (Parse Evercode), Ethiopia HIV/Leishmania (2 donors/group), and FRESH (Seq-Well, 4 donors) are designated exploratory per Section 8.

**Learned.**
- Zero malformed/unsigned tokens across all 10 samples confirms the Gemma 4 turn wrapper and prompt template are exact.
- Even on a single cell, `myc_knockdown_k562` output length varied **3.3×** across seeds (283–941 genes) with rank reordering — directly justifying `N = 5` samples per prompt and reporting `rank_stability`.
- Each `+GENE`/`-GENE` entry consumes ~2 tokens (sign + single-token gene symbol), so `MAX_NEW_TOKENS = 8192` caps generation at ~4,096 alternating genes.

**Next.** Commit the Gate 0 verification, updated `config.py`, `notebooks/gate0_kaggle_generate.ipynb`, and locked `PREREGISTRATION.md`; then download `GSE273781`/`GSE273785` + OneK1K and implement `scripts/01_baseline_audit.py`.

---

## 2026-12-09 — Gate 0 CPU stages pass (prompt, tokenizer, decoder)

**Goal.** Run `scripts/00_verify_reproduction.py --stages prompt,tokenizer,decoder`.

**Done.** All three passed at revision `6212145e0131d3744171739ea5232afc6aaa7c76`. Records with
hashes are in `results/gate0/{prompt,tokenizer,decoder}.json` (gitignored; rerun to regenerate).
Env: Python 3.13.5, numpy 2.5.5, scipy 1.18.1, torch 2.15.0+cpu, tokenizers 0.23.3,
huggingface_hub 2.6.0, safetensors 0.8.0.

- **prompt:** both card examples (Panobinostat/`tahoe`, MYC knockdown/`k562`, cell 0) are
  byte-identical to the card's reference code. SHA-256 `44f8f620…` and `ba54e1dd…`. Both validate.
  `controls_sample.json` covers exactly `k562` and `tahoe`, which confirms the config assumption.
- **tokenizer:** 4,128 and 4,484 tokens with the turn wrapper; first token is `<bos>`; all 1,000
  Source genes in each are single tokens. Leaves ~12K tokens for an 8,192-token generation.
- **decoder:** both decoders have `input_dim = 12`, `hidden_dims = [32, 32, 32]`. An empty Stage 1
  output reconstructs the baseline exactly (the prior-only arms are well defined). Synthetic
  10-gene output changes exactly 10 genes; output finite and non-negative.

**Broke.** `pip install torch safetensors --index-url <pytorch cpu>` fails because the PyTorch index
has no safetensors. Install them separately.

**Learned.**
- The decoders are tiny: three hidden layers of 32. Retraining one for Arm C is cheap on CPU.
- Source and Mean Global lists share 959/1000 (tahoe) and 961/1000 (k562) genes. The prior mostly
  re-orders genes rather than swapping them in. Whether an African prior changes the list *order*
  enough to move Stage 1 is an empirical question for the baseline audit. Observation only, one
  cell per dataset — not a finding.

**Not done.** The `generate` stage (needs a CUDA GPU and the 8B model). Gate 0 is not passed until it is.

**Next.** Run `--stages generate` on Kaggle/Colab, then fill in PREREGISTRATION.md (with the Arm B
note from the previous entry) and commit it.

---

## 2026-12-09 — Environment, model card read, Gate 0 written (not yet run)

**Goal.** Get tests running, read the model card against the scaffold, and write Gate 0.

**Done.**
- Local env: `.venv` on Python 3.13 (no conda on this laptop; `environment.yml` still says 3.11).
  CPU deps only: numpy, scipy, pandas, pyarrow, pytest, huggingface_hub. No torch yet.
  `pyproject.toml` licence changed to an SPDX string to silence a setuptools deprecation.
- Pinned `config.MODEL_REVISION = 6212145e0131d3744171739ea5232afc6aaa7c76` (Hub head on
  2026-12-09; model not gated). The card was read at that revision.
- `prompts.py`: preamble, section layout, `Target:` line and Gemma 4 turn wrapper copied from the card.
- `decoder.py`: `ExpressionDecoder`, `load_decoder`, `parse_genes`, `reconstruct` adapted from the
  card, with every download pinned to the revision. `decoder_io.py` holds the torch-free Hub access.
- `scripts/00_verify_reproduction.py`: four stages (prompt, tokenizer, decoder, generate). The card
  prints no finished prompt, so each example is built twice — with our code and with a verbatim copy
  of the card's functions — and must be byte-identical. Writes hashes to `results/gate0/`.
- `tests/test_prompts.py`: offline byte-identity tests against the card reference. 34 tests pass.

**Learned — the scaffold was wrong in four places.**
1. `Mean Global prediction:` is **not** the prior ranked by |shift|. It is the top-1,000 genes of
   `max(0, control + mean_delta)`, ranked by expression. `preprocess.ranked_genes_from_prior` did the
   former and has been removed. Every Arm B prompt would have been malformed.
2. The prompt has blank lines between sections and ends with `Target: `. The scaffold's builder had
   neither.
3. The decoder's second input is the mean-shift **baseline** at each listed gene, not raw control
   expression, despite the argument name. Unlisted genes keep the baseline, so an empty Stage 1
   output reconstructs the baseline exactly — which is what A0/B0 are.
4. Nadig/Replogle ships as four decoders (`hepg2`, `jurkat`, `k562`, `rpe1`), not `nadig/replogle`.

**Implication for the design.** Because the prior enters through the *prompt* (as a ranked list)
and through the *decoder baseline*, Arm B changes Stage 1's input as well as the reconstruction.
B vs A is not a pure "prior swap at Stage 2"; it needs fresh Stage 1 generations. Note this before
the preregistration is committed.

**Next.** Run Gate 0 stages `prompt,tokenizer` (≈140 MB of Hub JSON/tokenizer, CPU), then install
CPU torch and run `decoder`. `generate` runs on a GPU box.

---

## 2026-12-__ — Project set up

**Goal.** Scaffold the repository, write the preregistration, decide the design.

**Done.**
- Five-arm design settled (see `docs/design.md`). The two prior-only arms (A0, B0) are additions to
  the original plan — they cost no GPU and they answer the question a reviewer asks first.
- Preregistration written and committed before any analysis.
- Verified against the model card which implementation details are real: `load_decoder()`,
  `mean_delta_global.json`, the BatchNorm1d → Linear/ReLU → clamped-exponential decoder, and the
  12-feature input vector all exist as documented. Hidden layer widths are **not** published —
  they come from each decoder's `config.json`.

**Learned.** An earlier draft plan stated hidden dims as `[256, 128]`. That number is not in any
source. Check every architectural constant against `config.json` rather than against prose.

**Next.** `scripts/00_verify_reproduction.py` — reproduce the model card's Panobinostat/`tahoe` and
MYC-knockdown/`k562` examples exactly. Nothing proceeds until that passes.

---

## Template for new entries

```markdown
## YYYY-MM-DD — short title

**Goal.** What I set out to do.

**Done.** What actually happened. Commits, scripts, numbers.

**Broke.** What failed and why. Include the error if it cost more than an hour.

**Learned.** The thing I would tell someone starting this today.

**Next.** The single next action.
```
