# RUNBOOK -- real-tool format sweep (2026-09-10)

**Goal:** finish the format sweep with F1-F6 built from a REAL librosa MIR
extractor (`analysis/mir_extractors.py`) instead of the hand-designed
`tool_report`. Reviewer point: "you tested compliance with your own notation."

**Status when the last pod was killed (2026-09-09):** Qwen ~45% done
(26/60 files), pulled to `results/format_sweep_realtool/`. MF + AF3 not
started. **Resume-safe** -- re-running skips conditions already written.

**Preliminary Qwen result (n=22 tool-correct pairs, no-audio):** the
synthetic pattern replicates with real tool output --
F1=F3=100%, F4=F5=0%, F2=68%, F6=77%. Tool-wrong items (n=4): F1=0/4
(model follows the tool's wrong verdict). Needs full n + MF/AF3.

**Est. pod time:** structure+modulation, finish Qwen + full MF + AF3 on an
A100 SXM ~= 2 h + model loads. No Gemini key needed.

## 0. Pod setup

Same as `RUNBOOK_format_sweep_audio.md` sec.0, plus `librosa` is already in
the pip line there. Rsync these on top of the git clone:

```bash
cd ~/Desktop/Music_Understanding/experiments
RS="rsync -rlz --exclude=__pycache__ --exclude='*.pyc' -e 'ssh -p <PORT> -i ~/.ssh/id_ed25519'"
DEST="root@<IP>:/workspace/music-understanding/experiments"
eval $RS gpu/ $DEST/gpu/
eval $RS analysis/ $DEST/analysis/
eval $RS musicprobe/ $DEST/musicprobe/
eval $RS scripts/ $DEST/scripts/
eval $RS results/suite_c/ $DEST/results/suite_c/
eval $RS results/format_sweep_realtool/ $DEST/results/format_sweep_realtool/   # <-- resume
eval $RS assets/soundfonts/TimGM6mb.sf2 $DEST/assets/soundfonts/TimGM6mb.sf2
```

## 1. Regenerate stimuli (deterministic; verified byte-identical)

```bash
cd /workspace/music-understanding/experiments && . .venv/bin/activate
python scripts/regenerate_stimuli.py --kind structure    # prints PASS
python scripts/regenerate_stimuli.py --kind modulation   # prints PASS
python analysis/mir_extractors.py --selftest              # structure ~85%, modulation 100%
```

## 2. Run

```bash
cat > /tmp/rt.sh <<'EOF'
cd /workspace/music-understanding/experiments && . .venv/bin/activate
export HF_HOME=/workspace/hf
for M in qwen music_flamingo af3; do
  echo "=== $M $(date) ==="
  python gpu/eval_format_sweep_realtool.py --model $M --all-transpose --phenom structure,modulation
done
echo "ALL REALTOOL DONE $(date)"
EOF
nohup bash /tmp/rt.sh > /tmp/realtool.log 2>&1 < /dev/null & disown
tail -f /tmp/realtool.log
```

## 3. Pull back + analyse

```bash
rsync -az -e "ssh -p <PORT> -i ~/.ssh/id_ed25519" \
  root@<IP>:/workspace/music-understanding/experiments/results/format_sweep_realtool/ \
  ~/Desktop/Music_Understanding/experiments/results/format_sweep_realtool/
```

Then (laptop) score with `gpu/score_format_sweep.is_correct`, split by
`tool_correct_{a,b}`: the tool-CORRECT subset is the clean format comparison
with real tool output (expect the synthetic pattern); the tool-WRONG subset
answers "does the model follow a wrong tool verdict on F1?".

## 4. Take the pod down immediately after the rsync.
