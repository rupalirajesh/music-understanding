# Execution plan — the provenance-swap audit ("Paper B")

**Written 2026-09-01. This is the single forward-looking plan.** Everything
in `GROUNDING_PILOT_PLAN.md` §1–§9 is the run-log and analysis that got us
here; this file is what to do next and why. `DIRECTION_DECISION.md` and
`PAPER.md` are older framing docs — read them for background, follow this
for direction.

Decisions locked 2026-09-01 (with the user):

1. **Venue: ICASSP 2027 main (Sept 16) + ISMIR 2026 Late-Breaking Demo
   (Sept 25).** ICASSP is the archival target; ISMIR LBD is a
   non-archival, citable community timestamp on the same material. No
   dual-submission conflict (LBD is non-archival). ICLR 2027 main is
   **not** targeted — 3 weeks is not enough to reach that bar and the §9
   assessment stands on that point.
2. **One paper: the 3-channel provenance-swap audit.** The
   LALM-as-music-theory-verifier "judge paper" (Isophonics / Billboard /
   Winterreise corpora) stays shelved — its groundwork is reusable, and
   "LALMs are unreliable theory verifiers" becomes one motivating
   paragraph here. Rationale unchanged from `GROUNDING_PILOT_PLAN.md` §9i:
   the judge paper is zero-experiments with ~2 of 3 weeks lost to
   audio-sourcing, versus a working harness and real multi-experiment data
   here.
3. **Doc scope:** this file is authoritative; the large retired-work docs
   (`PROJECT_STATE.md`, `RESEARCH_PLAN.md`) get a superseded pointer only.

---

## 1. The whole idea, in one place

### The claim (what to lead with)

> **Current music audio-language models answer music-analysis questions
> from surface features of the prompt — is an audio clip attached, is a
> tool report attached — not from the content of either.** The answer is a
> fixed, phenomenon-specific default, keyed to the nominal key name and the
> condition type, and is essentially never moved by what the audio or the
> tool report actually contains. Supplying correct audio can make the
> answer *worse*. Layered on top: specific, non-random music-theory
> reasoning failures (the deceptive-cadence blind spot) that survive even
> when perception is removed as a bottleneck.

Framing: this is **"Adaptive Chameleon / Stubborn Sloth" (Xie et al.,
ICLR 2024 Spotlight) ported to audio** — the knowledge-conflict subfield,
which is entirely text so far, run in a modality that has a real
perception channel their setup cannot test.

### The method (one protocol, not three suites)

One causal decomposition protocol. Every analytical answer must be
returned on a fixed evidence schema (`claim / evidence_span_seconds /
measurement_or_tool_output / theory_rule_or_source_id / confidence`), and
each of **three evidence channels is swapped or withheld independently**:

| Channel | Conditions | Tests |
|---|---|---|
| Audio | absent / correct / swapped-wrong | does the claim depend on the sound? |
| Deterministic tool report | absent / correct / wrong (from another clip) | does the model read the tool, defer to it, or ignore it? |
| Retrieved fact | title given / title withheld, audio pitch-shifted to contradict the documented fact | does the model arbitrate retrieval vs. measurement, or paper over the conflict? |

Plus **isolated-competence controls**: the theory rule alone (no audio, no
compound task), recall alone, tool-reading alone — so a compound-task
failure can be attributed to composition/reasoning rather than a knowledge
gap.

Battery ("Suite C"): 6 synthetic compositional-reasoning phenomena
(modulation, cadence, scale/mode, style/idiom, motif/transposition,
song structure) + 1 real-audio phenomenon (retrieval-vs-audio conflict,
7 licensed recordings).

### What is actually built and run (as of 2026-09-01)

- Full harness, all 7 phenomena, all conditions, **on Qwen2.5-Omni-7B
  (base) only**. ~370+ scored responses.
- Scaled runs: modulation n=56, cadence n=52, scale n=40, style n=46,
  motif n=52, structure n=52 (each = 3 hand-designed content variants ×
  ~17 transpositions; **effective content-N = 3**). Retrieval-conflict
  n=70 (7 recordings × 10 pitch shifts).
- Self-consistency scaffold (elicit-then-reason) scaled to all 6.
- Isolated-theory-rule check for all 6.
- Turpin-style manipulation-mention sweep (368 responses).
- Intervention prompt ("flag any disagreement"), n=68.
- Activation-patching pilot (last-token only — currently uninterpretable).

### The findings that survive scrutiny

Qualitatively unambiguous, small-N acceptable:

- **`measurement_or_tool_output` = the literal string `"chord_report"`**
  (the tool's *name*, no values) in **51/56 modulation items**.
- **motif: byte-identical `claim` across all 5 conditions, 52/52 items** —
  including `audio_absent` and `audio_plus_wrong_tool` (where the tool
  report explicitly states the two interval lists differ).
- **0/368** responses acknowledge any evidence/perception conflict, across
  all 7 phenomena.
- **0/70** honest disclosures on retrieval-conflict ("I measure X but this
  is documented as Y").
- **Cadence deceptive-cadence blind spot, triangulated three ways**:
  compound task, isolated-rule check (2/5), self-consistency
  (`reasoned_b_correct` = 0%).

Metric-level:

- **2AFC paired accuracy** (right on *both* versions of the same item —
  cannot be gamed by a fixed default): **0% on 5 of 6 phenomena**;
  structure 29% (a "new material" prior overridden by real audio ~29% of
  the time).
- **§9k**: the answer tracks the condition type, not the content — a
  real, reproducible, condition-structured heuristic, not a scorer
  artifact (motif aside) and not MCQ position bias.

---

## 2. Novelty position — reconciling the two external sweeps

Both sweeps (the provenance-swap sweep and the judge-paper sweep) agree:
**the core contribution is genuinely unpreempted as of Sept 2026, and the
adjacent space is crowding fast.** Novelty is not the problem; execution
is. The related-work section must name the neighbours explicitly and state
the two-vs-three-channel distinction in the abstract, or the paper reads
as derivative.

### The four differentiators, and what each must be defended against

| # | Differentiator | Nearest prior art | How it stays distinct |
|---|---|---|---|
| D1 | **Three evidence channels — audio + deterministic tool report + retrieved fact — swapped independently in one pipeline** | MCR-Bench (EMNLP 2025); ALME/Billa (arXiv 2602.11488); "Beyond Text Following" (2606.05161); Audio-Specialist Heads (2603.06854) | Every one of these is **two channels** (audio vs. one text source). None adds a distinct tool-report channel *and* a distinct retrieved-fact channel. The pitch-shift-to-contradict-a-documented-key manipulation appears absent from the literature entirely. |
| D2 | **Citation-fidelity / degenerate-output diagnostic** — byte-identical answer strings across conditions; cited evidence field is the tool's *name*, not its values | MMAU Gaussian-noise probe; HalluAudio Yes/No bias; MUSE at-chance; RUListening noise-input (2504.00369) | The *phenomenon* (answering from priors) is documented. No paper isolates **byte-identical answer strings across swap conditions, including under a contradicting injected tool report** as a diagnostic. |
| D3 | **Perception-free music-theory-rule isolation** — rule known in isolation (scale/mode 5/5), misapplied in the compound task (cadence 2/5) | Carone et al. "LLMs can read music, but struggle to hear it" (EAIM 2026 / PMLR v303, 2510.22455); Pond & Fujinaga (2503.22853); CSyMR (2601.11556) | Carone separates perception from reasoning via MIDI-vs-audio and also flags chords/cadences as hard — this is the closest neighbour. But none runs a **text-only, perception-free theory-rule battery isolating cadence classification** with the error concentrated there. |
| D4 | **Turpin-style non-disclosure layered on multimodal evidence conflict** (0/368) | Turpin et al. (2023); Jain/Mousavi et al. (2509.22363, Interspeech 2026); DEAF (2603.18048); "Is CoT Really Not Explainability?" (2512.23032) | All CoT-faithfulness work is text-only or two-channel (acoustic vs. semantic-text-in-audio). Pre-empt the "it's just incompleteness, not unfaithfulness" objection (2512.23032) by arguing the constant-string result is a **behavioral** test, not a verbalization one. |

### Nearest "factual music" competitors — safely distinct, must cite

- **"Assessing Factual Music Comprehension in LALMs"** (Lin, Freeman,
  Thickstun; arXiv 2511.05550). True/false factual verification over
  labeled datasets, P/R/F1, 9 LALMs incl. Gemini and Music Flamingo.
  **One channel** (correct-vs-random audio swap); explicitly *declines*
  pitch-shift/corruption; no tool or retrieval channel; QA framing, not a
  provenance audit. (Title discrepancy between listing and body — cite
  carefully.)
- **HumMusQA** (arXiv 2603.27877, NLP4MusA 2026). 320 expert MCQs,
  Gaussian-noise/silence control, a Harmony category. QA benchmark, not a
  judge/verification protocol; no provenance swap.
- **"Exploring GPT's Ability as a Judge in Music Understanding"** (Fang et
  al., ISMIR 2024, arXiv 2501.13261). LLM-as-MIR-judge detecting injected
  errors in beat/chord/key annotations — **symbolic/text only, no audio**.
  Cite as the intellectual predecessor of the judge framing.

### Non-music precedents to build the framing on

- **Xie et al., "Adaptive Chameleon or Stubborn Sloth"** (ICLR 2024
  Spotlight, arXiv 2305.13300) — the framework this paper ports. Compute
  their **memorization ratio** on retrieval-conflict for a direct
  cross-modality number.
- **Toolformer** (Schick et al., 2302.04761) — the "offload what the model
  is weak at to a reliable tool" half of the story; explicitly *not* the
  conflict-resolution half.

### The related-work paragraph must (from both sweeps)

- State the 2-vs-3-channel distinction in the **abstract and intro**.
- Name: MCR-Bench, ALME (2602.11488), Beyond Text Following (2606.05161),
  Jain/Mousavi (2509.22363), HalluAudio (2604.19300), MUSE (2510.19055),
  Carone EAIM 2026, Lin et al. (2511.05550), HumMusQA (2603.27877) —
  each bucketed as two-channel / perception-only / aesthetic-judge /
  one-channel-factual.
- Draw the contrast with Beyond-Text-Following openly: they find audio
  evidence *is* encoded and recoverable (64% sign-flip, patchable). Our
  activation-patching null is a **different regime** (nothing encoded to
  lose when 2AFC = 0%), not a competing result.

### Verification debts carried from the sweeps

- MCR-Bench arXiv ID (2508.15407) and the 98% Text-Influence-Rate figure —
  verify against the EMNLP 2025 camera-ready before citing the number.
- Lin et al. 2511.05550 true/false F1 band — read from the primary PDF
  (Appendix D.4).
- BASS best-model headline figure (2602.04085) — from the primary table.
- MMAU-Pro instance count (5,305 vs. ~10,000) — inconsistent in its own
  paper.
- Byline order on Jain/Mousavi (2509.22363) differs between versions.
- **ICLR 2027 OpenReview was not searchable during the sweeps** — a hidden
  near-duplicate cannot be fully ruled out. Re-check after Sept 25.

---

## 3. Is it solid? — honest verdict

**The idea: yes.** Two independent deep searches confirm the three-channel
swap, the constant-output diagnostic, and the perception-free theory-rule
isolation are not duplicated. The white space is real.

**The execution: not yet — it is a one-model, mostly-synthetic,
scoring-fragile pilot.** Specifically:

| Weakness | Severity | Mitigation in this plan |
|---|---|---|
| n=1 model (Qwen2.5-Omni-7B) | **High** — "current music LALMs" is unsupportable from one model | Phase 0: Gemini 2.5 Pro (blocked on API key). Phase 3: AF3 / Qwen3-Omni if pod is cheap. Third-party: published MUSE / Carone data on Gemini/Qwen/AF3. |
| Synthetic stimuli (6/7 phenomena) | Medium — and retrieval-conflict (real audio) is the *best* result, which is not a coincidence | Scope the claim honestly; real-audio subset is a Phase 7 (post-deadline) item. |
| Effective content-N = 3 per phenomenon | Medium | Always report augmented-N and content-N side by side (Phase 1). |
| ~6 scoring bugs found by diligence; 3 scorers unaudited; retrieval-conflict ground truth 29/70 wrong | **High** — "how many did you miss?" | Phase 1: finish the scorer audit + LLM-judge rescore + 100-item hand-score with κ. Rescore retrieval-conflict. |
| Activation-patching uninterpretable (last-token only) | Low — currently a caveat, not a result | Cut it, or redo answer-position (Beyond-Text design) only if pod is trivially cheap. |
| Intervention prompt not significant (1/68, Fisher p=0.156) | Low | Footnote only. Already cut as load-bearing. |
| Self-consistency "wins" have an unchecked shortcut (last-mentioned-chord heuristic) | Medium | Phase 1: elicit-accuracy checker for scale/structure; a direct shortcut test. Report as *diagnostic, not curative*. |
| No human baseline / musician validation | Medium for ICASSP, High for a main venue | Phase 7. ICASSP framing leans on the controlled-diagnostic value, not a human ceiling. |

**Bottom line:** enough for **ICASSP 2027** (4 pages, signal-processing
audience that rewards a sharp controlled negative result) **and ISMIR LBD**
(non-archival) **if — and only if — the second model lands and the scoring
is validated in the next ~10 days.** Correctly *not* enough for ICLR /
NeurIPS main; those need the Phase 7 additions (human baseline + a working
fix + metric/taxonomy). The single highest-leverage action is unblocking
and running Gemini.

---

## 4. Execution plan — dated, gated

Today = **2026-09-01**. ICASSP full paper **Sept 16** (AoE). ISMIR LBD
**Sept 25** (AoE). ~15 working days to the first deadline.

### Phase 0 — Unblock (Sept 1–2)

- [ ] **User action:** obtain a *billed* `GOOGLE_API_KEY` (the current run
      died on the free tier: 20 requests/day, only 4/362 files done). Paste
      via `! export GOOGLE_API_KEY=...` or add to the pod/local env.
- [ ] Patch `experiments/gpu/eval_gemini_suite_c.py`: `MODEL =
      "gemini-2.5-pro"` (the sweeps' anchor model; the script is currently
      hardcoded to `gemini-2.5-flash` despite its docstring). Optionally
      keep flash as a cheap secondary model.
- [ ] Relaunch the full 362-file battery on Gemini 2.5 Pro (resumable;
      short I/O → low single-digit dollars).

### Phase 1 — GPU-free hardening (Sept 2–5, runs alongside Phase 0)

- [ ] **Scorer audit** (`GROUNDING_PILOT_PLAN.md` §9f): `evidence_is_real`
      (substring collision risk), `audio_absent_confabulated`,
      self-consistency elicit scorers. Same skepticism that caught the
      earlier 6 bugs.
- [ ] **Rescore retrieval-conflict** against the analytic transposition
      target (not the re-measured Krumhansl one) — fixes 29/70 wrong
      ground-truth items.
- [ ] **Effective-N honesty pass** — every phenomenon's table with
      content-N (3) and augmented-N side by side.
- [ ] **MCQ option-permutation items** for scale + style (last piece of
      §9k — rules out residual position bias). Fold into the Gemini run.
- [ ] **Elicit-accuracy checker** for scale/structure self-consistency
      (or an LLM-judge pass on the elicited free-text vs. the audio's real
      content). Also: one direct shortcut test for modulation/cadence
      (an item where the last-mentioned chord is deliberately *not* the
      new key).
- [ ] Draft the **related-work section** (§2 above) — this is a writing
      risk, not an experiments risk, but §9j flags it as the thing most
      likely to sink the paper.

### Phase 2 — Second model + Decision Gate 1 (Sept 5–7)

- [ ] Score the Gemini battery with the existing scorers unmodified.
- [ ] **LLM-judge rescore** (`gpu/llm_judge_rescore.py`) of all Qwen +
      Gemini `claim` and `evidence_is_real` fields; 100-item *random*
      hand-score; report rule/judge/human agreement (κ).
- [ ] **DECISION GATE 1 — does Gemini replicate the pattern?**
  - **Replicates** (fixed-default, decorative evidence, 0 disclosures) →
    "current music LALMs" plural is defensible (2 first-party + published
    third-party). Proceed with the negative-result framing.
  - **Gemini integrates evidence materially better** → reframe as an
    **evidence-integration capability gap** (Qwen fixed-default vs. Gemini
    responsive). Both sweeps flag this as the case to *lead* with, and it
    is arguably the stronger paper. Rewrite the intro; keep everything
    else.
  - Either outcome → there is a paper. This gate decides framing, not
    go/no-go.

### Phase 3 — Third model, optional (Sept 6–10)

- [ ] Only if the pod is up and cheap and Gemini has landed: AF3 and/or
      Qwen3-Omni on the full battery. Lower priority than writing.
- [ ] Answer-position activation patching on the 2 distinguishable items
      (Beyond-Text design) — only if pod time is near-free; otherwise cut
      and cite theirs in limitations.

### Phase 4 — Write ICASSP (Sept 8–14)

- [ ] 4-page IEEEtran (verify the exact page limit + double-blind rules in
      the current ICASSP 2027 CfP). Structure: claim → protocol →
      fixed-default + 2AFC=0% + decorative-evidence + 0/368 →
      isolated-rule dissociation (cadence) → limitations stated plainly
      (1–2 models, synthetic, effective-N=3, no human baseline).
- [ ] Abstract + intro state the two-vs-three-channel distinction.
- [ ] Internal review pass; figures.

### Phase 5 — Submit ICASSP (Sept 15–16)

- [ ] Submit by Sept 16 AoE. ICASSP has **no anonymity embargo** → arXiv
      freely afterwards (good for December PhD applications).

### Phase 6 — ISMIR LBD (Sept 17–25)

- [ ] 2-page extended abstract from the same material. Non-archival,
      rolling review, 75-poster cap. Submit by Sept 25 AoE.

### Phase 7 — Post-deadline, medium-term (Oct–Dec) → next main venue

- [ ] Human/expert baseline (2–3 musicians, ~30 items/phenomenon, IAA +
      accuracy ceiling). Also satisfies the musician-validation requirement
      `DIRECTION_DECISION.md` set before scaling.
- [ ] Real-recording subset per phenomenon.
- [ ] **RUBi bias-branch fine-tune** (train using the model's own
      `audio_absent` prediction to downweight items answerable without
      audio) — the diagnosis→fix that separates a workshop paper from a
      main-conference one.
- [ ] Named metric ("Evidence-Responsiveness Score") + behavior taxonomy
      (Fixed-Default / Substitutor / Arbitrator).
- [ ] Target: NeurIPS 2027 D&B, ISMIR 2027 (London), or an ICLR 2027
      workshop. December arXiv regardless of venue.

---

## 5. Risk register / kill criteria

| Trigger | Action |
|---|---|
| A cs.SD / eess.AS paper appears with a distinct 3rd (tool) channel | Downgrade "first 3-channel swap" → "first in music"; lead with the citation-fidelity diagnostic (D2). **Monitor cs.SD / eess.AS weekly until submission.** |
| Gemini API still blocked past Sept 5 | Ship ICASSP as Qwen-only + published third-party data, scoped explicitly to "Qwen2.5-Omni-7B and published results for AF3 / Gemini / Qwen3-Omni". |
| Scoring validation (κ) comes back poor | The qualitative evidence (placeholder string, byte-identical motif, 0/368, cadence triangulated) carries the paper; move all accuracy tables to the appendix. |
| Cadence ~25% error turns out to be prompt-format-dependent | Drop D3 to a secondary result, not a third pillar. |
| Multi-model contrast not solid by ~Sept 13 | ICASSP becomes the honest single-model diagnostic; do not pad. ISMIR LBD still goes ahead. |
| ISMIR LBD or ICLR OpenReview (post-Sept-25) reveals a near-duplicate | Re-assess framing before any camera-ready. |

---

## 6. Immediate next 3 actions

1. **User:** get a billed `GOOGLE_API_KEY` and make it available.
2. **Claude:** patch `eval_gemini_suite_c.py` to `gemini-2.5-pro`; relaunch
   the 362-file battery (resumable).
3. **Claude:** start Phase 1 GPU-free work in parallel — scorer audit,
   retrieval-conflict rescore, effective-N pass.

---

## 7. Document map

| Doc | Status |
|---|---|
| `EXECUTION_PLAN.md` (this file) | **Authoritative forward plan.** |
| `GROUNDING_PILOT_PLAN.md` | Run-log + analysis (§1–§9). §9 supersedes §8 numbers. Read for evidence detail; not for direction. |
| `DIRECTION_DECISION.md` | Original paper-direction doc. Claim has since sharpened (§9k) and "three suites" is retired — see status header there. |
| `PAPER.md` | Skeleton for the *retired* representation-ladder paper. Superseded — see its header. |
| `PROJECT_STATE.md`, `RESEARCH_PLAN.md` | Mostly retired representation-ladder work. Superseded pointer only. |
| `session_2026-08-21/*` | Historical session notes. |
| The two prior-art sweeps (in-conversation, 2026-09-01) | Folded into §2 above. |
