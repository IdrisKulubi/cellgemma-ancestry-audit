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
