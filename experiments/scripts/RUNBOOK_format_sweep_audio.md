# RUNBOOK — full-scale audio-crossed format sweep (2026-09-09)

**Goal:** fill in the `__audio` conditions of the format sweep at full n
(currently n≤30/model; noaudio is n=113). Closes the "we never showed the
format effect holds *with audio in the prompt*" gap.

**Est. pod time:** structure + modulation only, 3 open models ≈ **3 h**
(~2 h generation + ~1 h model loads/downloads). All 4 phenomena ≈ 5–6 h.
A100 SXM 80 GB ($1.59/hr) is plenty — same as before.

**Nothing here needs a Gemini key.** This is Qwen / MF / AF3, local on the pod.

---

## 0. Pod setup (fresh A100 SXM) — clone the tracked base, then rsync the rest

The GitHub repo is many commits behind local (most of `experiments/gpu/`
was never committed) — so: clone for the directory skeleton + requirements,
then rsync the working tree on top. Same pattern that worked 2026-09-04.

```bash
# --- on the pod ---
ssh -p <PORT> root@<IP> -i ~/.ssh/id_ed25519
git clone --branch rupali-music --single-branch \
  https://github.com/rupalirajesh/music-understanding.git /workspace/music-understanding
cd /workspace/music-understanding
apt-get update -qq && apt-get install -y -qq fluidsynth
python3 -m venv experiments/.venv && . experiments/.venv/bin/activate
pip install -q --upgrade pip
pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -q transformers accelerate peft datasets soundfile librosa google-genai requests
pip install -q -r experiments/requirements.txt
python -c "import torch; print('CUDA', torch.cuda.is_available())"
```

```bash
# --- on your laptop: push the current working tree (code + small results only) ---
cd ~/Desktop/Music_Understanding/experiments
RS="rsync -rlz --exclude='__pycache__' --exclude='*.pyc' -e 'ssh -p <PORT> -i ~/.ssh/id_ed25519'"
DEST="root@<IP>:/workspace/music-understanding/experiments"

eval $RS gpu/          $DEST/gpu/
eval $RS scripts/      $DEST/scripts/
eval $RS musicprobe/   $DEST/musicprobe/
eval $RS analysis/     $DEST/analysis/
eval $RS manifests/    $DEST/manifests/
eval $RS results/suite_c/       $DEST/results/suite_c/        # item dicts (~9 MB)
eval $RS results/format_sweep/  $DEST/results/format_sweep/   # noaudio data, for resume (~6 MB)
eval $RS assets/soundfonts/TimGM6mb.sf2  $DEST/assets/soundfonts/TimGM6mb.sf2   # 5.7 MB
```

(stimuli WAVs are NOT synced — regenerated on the pod in step 2, ~800 MB saved)

## 1. Regenerate stimuli on the pod (deterministic — NO 800 MB rsync)

```bash
cd /workspace/music-understanding/experiments && . .venv/bin/activate
python scripts/regenerate_stimuli.py --kind structure
python scripts/regenerate_stimuli.py --kind modulation
# (only if running the full 4-phenom version:)
python scripts/regenerate_stimuli.py --kind cadence
python scripts/regenerate_stimuli.py --kind scale
```

**Expected and harmless:** this prints ~40 `MISMATCHES` per phenomenon
of magnitude ≤0.02 in the `structure_report` / tool-report similarity
fields. That's DSP-library float drift (librosa/numpy version), NOT an
audio-render problem — the WAV bytes are identical across renders
(verified 2026-09-09). The format sweep reads tool-report *text* from the
rsynced `results/suite_c/` item dicts, not from the regenerated audio, so
this drift never reaches the eval. The load-bearing number (`s1_s3` = 1.0
for ABA, ≈0/neg for ABC) does not move. Proceed unless a mismatch is
>0.1 or `s1_s3` itself flips sign.

## 2. Run — resumes, skips every condition already done

```bash
cd /workspace/music-understanding/experiments

# one detached script, all 3 models in sequence (one GPU). fast path =
# the 2 clean phenomena. For the full run, change PH to
# structure,cadence,scale,modulation
cat > /tmp/run_fmt.sh <<'EOF'
cd /workspace/music-understanding/experiments && . .venv/bin/activate
PH=structure,modulation
for M in qwen music_flamingo af3; do
  echo "=== $M $(date) ==="
  python gpu/eval_format_sweep.py --model $M --all-transpose --phenom $PH
done
echo "ALL DONE $(date)"
EOF
nohup bash /tmp/run_fmt.sh > /tmp/fmtsweep.log 2>&1 < /dev/null & disown
```

Watch: `tail -f /tmp/fmtsweep.log`. Ends with `ALL DONE`. Each model
writes into `results/format_sweep/*.json` incrementally (safe to
kill/resume — re-running skips every `__audio` condition already
written).

## 3. Pull back + analyze (on laptop)

```bash
rsync -az -e "ssh -p <PORT> -i ~/.ssh/id_ed25519" \
  root@<IP>:/workspace/music-understanding/experiments/results/format_sweep/ \
  ~/Desktop/Music_Understanding/experiments/results/format_sweep/

cd ~/Desktop/Music_Understanding/experiments
.venv/bin/python analysis/format_sweep_analysis.py   # -> paper/format_sweep.json + printed tables
```

The analysis auto-picks up the new `__audio` n. Compare the `-- audio --`
block per model to the `-- noaudio --` block: the claim lands if the
F1−F4 delta and the negative Spearman ρ hold with n≥60 and CIs excluding 0.

## 4. Take the pod down

As soon as step 3's rsync completes and `analysis/format_sweep_analysis.py`
runs clean on the laptop. Nothing else on the pod is needed.

If a Gemini key landed and you want the frontier contrast at matching n:
`python gpu/eval_format_sweep.py --model gemini-2.5-flash --all-transpose
--noaudio --phenom structure,modulation` — API, no pod, ~$1, ~1 h. Run it
from the laptop after `export GOOGLE_API_KEY=...`.

---

## Optional, same session if the pod is up anyway (cheap add-ons)

- **B2 shortcut check at larger n** — currently n=6, "suggestive not
  settled". `gpu/eval_shortcut_check.py` + more items in
  `scripts/generate_shortcut_check.py` (bump `TRANSPOSES`).
- **elicit-then-reason on MF / AF3** — the fix is Qwen-only so far
  (RUNDOWN §5.3b open item 1). `gpu/eval_selfconsistency_scaled.py`
  already takes `--model music_flamingo` / `af3`.
