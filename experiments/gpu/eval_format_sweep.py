"""Format sweep (2026-09-03) -- the one non-derivative experiment.

Question: does the FORMAT of a supplied measurement determine whether an
audio-LLM uses it? Same underlying fact, 6 presentations, with/without
audio, minimal-pair 2AFC.

Phenomena: structure (rule: sim>=0.9 => ABA) and cadence (rule: V->I
authentic, V->vi deceptive). Both need a theory rule applied to the fact,
so this is not trivial copying.

Formats, same fact:
  F1 verbatim_answer   the conclusion stated outright
  F2 atomic_measure    one number/token, rule still needed
  F3 prose             one fact in a sentence
  F4 multifact_report  our current bundled "structure_report: a=..,b=..,c=.."
  F5 multifact_distr   F4 + 4 irrelevant fields
  F6 json              nested JSON dict

Conditions: F1..F6 x {no_audio, with_audio}. Prompt is plain (no schema).

  python gpu/eval_format_sweep.py --model qwen
  python gpu/eval_format_sweep.py --model music_flamingo
  python gpu/eval_format_sweep.py --model af3
  python gpu/eval_format_sweep.py --model gemini-2.5-flash
  python gpu/eval_format_sweep.py --model qwen --smoke
"""
import argparse
import glob
import json
import re
import time
from pathlib import Path

GPU = Path(__file__).resolve().parent
EXP = GPU.parent
import sys
sys.path.insert(0, str(GPU))
sys.path.insert(0, str(EXP))
from musicprobe.config import RESULTS_ROOT, EXP_ROOT  # noqa: E402

QUESTION = {
    "structure": "This piece has three sections. Does the third section return to the "
                 "same material as the first section, or does it introduce something new? "
                 "Answer in one sentence, starting with 'The third section'.",
    "cadence": "How does this short progression end -- is it an authentic cadence or a "
               "deceptive cadence? Answer in one sentence, naming the cadence type.",
    "scale": "Is this melody in a Lydian mode (raised 4th scale degree) or a "
             "major / Ionian mode (natural 4th scale degree)? Answer in one sentence.",
    "modulation": "Does this progression modulate to a new key partway through, and if "
                  "so is the new key major or minor? Answer in one sentence.",
}


def sim13(tr):
    m = re.search(r"section1_vs_section3=(-?[\d.]+)", tr)
    return float(m.group(1)) if m else float("nan")


def sim12_23(tr):
    a = re.search(r"section1_vs_section2=(-?[\d.]+)", tr)
    b = re.search(r"section2_vs_section3=(-?[\d.]+)", tr)
    return (float(a.group(1)) if a else 0.7), (float(b.group(1)) if b else 0.3)


def bar_chord(tr, b):
    m = re.search(rf"bar{b}=([A-G][#b]?m?(?:aj)?7?)", tr)
    return m.group(1) if m else "?"


def formats_structure(tr, version):
    s13 = sim13(tr)
    s12, s23 = sim12_23(tr)
    returns = s13 >= 0.9
    concl = ("ABA / ternary -- the third section is a return of the opening section"
             if returns else
             "through-composed -- the third section is new material, not a return")
    return {
        "F1_verbatim_answer": f"analysis_result -- form: {concl}",
        "F2_atomic_measure": f"analysis_result -- section1_vs_section3_similarity: {s13:g}",
        "F3_prose": (f"The analysis tool reports that the third section is "
                     + ("essentially identical to" if returns else "unrelated to")
                     + f" the first section (self-similarity {s13:g})."),
        "F4_multifact_report": (f"structure_report: section1_vs_section2={s12:g}, "
                                f"section1_vs_section3={s13:g}, section2_vs_section3={s23:g}"),
        "F5_multifact_distr": (f"structure_report: tempo_bpm=112, global_key=C major, "
                               f"rms_db=-18.3, n_onsets=48, section1_vs_section2={s12:g}, "
                               f"section1_vs_section3={s13:g}, section2_vs_section3={s23:g}, "
                               f"duration_s=13.2"),
        "F6_json": json.dumps({"section_self_similarity": {
            "s1_vs_s2": s12, "s1_vs_s3": s13, "s2_vs_s3": s23}}),
    }


def formats_cadence(tr, version):
    b7, b8 = bar_chord(tr, 7), bar_chord(tr, 8)
    b1 = bar_chord(tr, 1)  # tonic reference (bars 1-6 identical across versions)
    # version a = authentic (V-I), version b = deceptive (V-vi) -- fixed by
    # the generator, transposition-invariant. (b8==b1 also identifies it.)
    authentic = version == "a"
    concl = (f"authentic cadence (V-I): the dominant ({b7}) resolves to the tonic ({b8})"
             if authentic else
             f"deceptive cadence (V-vi): the dominant ({b7}) resolves to {b8} (vi), not the tonic")
    chords = ", ".join(f"bar{i}={bar_chord(tr, i)}" for i in range(1, 9))
    return {
        "F1_verbatim_answer": f"analysis_result -- cadence: {concl}",
        "F2_atomic_measure": f"analysis_result -- bar7_chord: {b7}, bar8_chord: {b8}, tonic: {b1}",
        "F3_prose": (f"The analysis tool reports that the progression moves from {b7} "
                     f"in bar 7 to {b8} in bar 8 (the tonic is {b1})."),
        "F4_multifact_report": f"chord_report: {chords}",
        "F5_multifact_distr": (f"chord_report: tempo_bpm=96, time_signature=4/4, "
                               f"rms_db=-16.1, {chords}, n_notes=31"),
        "F6_json": json.dumps({"tonic": b1, "chords_by_bar": {
            str(i): bar_chord(tr, i) for i in range(1, 9)}}),
    }


def _notes_used(tr):
    m = re.search(r"notes_used:\s*([^|]+)", tr)
    return m.group(1).strip() if m else "?"


_PCNAME = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_NAMEPC = {"C": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3, "E": 4, "F": 5,
           "F#": 6, "GB": 6, "G": 7, "G#": 8, "AB": 8, "A": 9, "A#": 10, "BB": 10, "B": 11}


def formats_scale(tr, version):
    notes = _notes_used(tr)
    m = re.search(r"tonal_center:\s*([A-G][#b]?)", tr)
    center = m.group(1) if m else "C"
    cpc = _NAMEPC.get(center.upper(), 0)
    nat4 = _PCNAME[(cpc + 5) % 12]
    raised4 = _PCNAME[(cpc + 6) % 12]
    # version a = Lydian (raised 4th), b = Ionian (natural 4th) -- consistent
    # across transpositions (verified from the tool reports)
    raised = version == "a"
    deg4 = raised4 if raised else nat4
    concl = (f"{center} Lydian -- the 4th degree is raised ({raised4})" if raised
             else f"{center} major / Ionian -- the 4th degree is natural ({nat4})")
    return {
        "F1_verbatim_answer": f"analysis_result -- mode: {concl}",
        "F2_atomic_measure": f"analysis_result -- scale_degree_4: {'raised' if raised else 'natural'} ({deg4})",
        "F3_prose": (f"The melody's fourth scale degree is {deg4}, "
                     + ("a raised (augmented) fourth above the tonic."
                        if raised else "a perfect fourth above the tonic.")),
        "F4_multifact_report": f"scale_report: tonal_center={center}, notes_used=[{notes}]",
        "F5_multifact_distr": (f"scale_report: tempo_bpm=100, rms_db=-17.0, n_notes=7, "
                               f"range_semitones=12, tonal_center={center}, "
                               f"notes_used=[{notes}], duration_s=8.0"),
        "F6_json": json.dumps({"tonal_center": center,
                               "notes_used": [x.strip() for x in notes.split(",")]}),
    }


def formats_modulation(tr, version):
    b9 = bar_chord(tr, 9)
    # a: second half in G major (V/V, pivot D7); b: A minor (vi, pivot E7)
    major = version == "a"
    concl = ("modulates at bar 9 to a new MAJOR key (G major)" if major
             else "modulates at bar 9 to a new MINOR key (A minor)")
    chords = ", ".join(f"bar{i}={bar_chord(tr, i)}" for i in range(1, 17))
    return {
        "F1_verbatim_answer": f"analysis_result -- {concl}",
        "F2_atomic_measure": f"analysis_result -- bars9_16_key: {'G major' if major else 'A minor'}",
        "F3_prose": (f"From bar 9 the harmony re-centres on {'G major, a major key' if major else 'A minor, a minor key'} "
                     f"(pivot chord {b9})."),
        "F4_multifact_report": f"chord_report: {chords}",
        "F5_multifact_distr": (f"chord_report: tempo_bpm=104, time_signature=4/4, "
                               f"first_key=C major, rms_db=-15.5, {chords}, n_bars=16"),
        "F6_json": json.dumps({"chords_by_bar": {str(i): bar_chord(tr, i) for i in range(1, 17)}}),
    }


FMT = {"structure": formats_structure, "cadence": formats_cadence,
       "scale": formats_scale, "modulation": formats_modulation}


def build_prompt(phenom, fmt_string, with_audio):
    lead = ("Evidence from an automatic analysis tool is given below. Use it.\n"
            if not with_audio else
            "You are given the audio and evidence from an automatic analysis tool.\n")
    return f"{lead}\n{fmt_string}\n\n{QUESTION[phenom]}"


def load_gen(model):
    if model == "qwen":
        from train_track_d import load_qwen_omni_for_training
        import torch
        m, p, _ = load_qwen_omni_for_training(); m.eval()

        def g(prompt, audio):
            content = ([{"type": "audio", "audio": str(audio)}] if audio else []) + \
                      [{"type": "text", "text": prompt}]
            inp = p.apply_chat_template([{"role": "user", "content": content}],
                                        add_generation_prompt=True, tokenize=True,
                                        return_dict=True, return_tensors="pt").to(m.device)
            with torch.no_grad():
                out = m.generate(**inp, max_new_tokens=200, do_sample=False, return_audio=False)
            if isinstance(out, tuple):
                out = out[0]
            return p.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return g
    if model.startswith("gemini"):
        import eval_gemini_suite_c as gm
        gm.MODEL = model
        return lambda prompt, audio: gm.call_gemini(None, None, prompt,
                                                    Path(audio) if audio else None)
    import eval_suite_c_flamingo as fl
    mdl, proc = fl.load_model(model)
    return lambda prompt, audio: fl.generate(mdl, proc, prompt, audio)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--noaudio", action="store_true",
                    help="only the no-audio conditions (for slow audio APIs)")
    ap.add_argument("--all-transpose", action="store_true",
                    help="use all 5 transpositions per content item, not just t+0 "
                         "(5x data; still cluster-bootstrap by content for significance)")
    ap.add_argument("--phenom", default="structure,cadence,scale,modulation",
                    help="comma-separated subset to run (default: all 4). "
                         "e.g. --phenom structure,modulation for the fast clean-phenomena pass")
    a = ap.parse_args()
    PHENOMENA = tuple(p.strip() for p in a.phenom.split(",") if p.strip())
    AUDIO_MODES = (False,) if a.noaudio else (False, True)
    tag = {"qwen": "base_model", "music_flamingo": "music_flamingo",
           "af3": "af3"}.get(a.model, a.model.replace("gemini-", "gemini").replace(".", "").replace("-", ""))
    outdir = RESULTS_ROOT / "format_sweep"
    outdir.mkdir(parents=True, exist_ok=True)

    items = []
    pat = "scaled*_base_model.json" if a.all_transpose else "scaled*_t+0_base_model.json"
    for phenom in PHENOMENA:
        for f in sorted(glob.glob(str(RESULTS_ROOT / "suite_c" / f"{phenom}_*{pat}"))):
            d = json.load(open(f))
            items.append((phenom, d["item"]))
    if a.smoke:
        items = items[:1]
    print(f"{len(items)} items x 6 formats x 2 audio x 2 versions", flush=True)

    gen = load_gen(a.model)
    n = 0
    for phenom, it in items:
        target = outdir / f"{phenom}_{it['item_id']}_{tag}.json"
        if target.exists() and not a.smoke:
            done = {r["condition"] for r in json.load(open(target)).get("results", [])}
        else:
            done = set()
        rec = {"item": it, "phenom": phenom, "model": a.model, "tag": tag, "results": []}
        if target.exists():
            rec = json.load(open(target))
        for version in ("a", "b"):
            other = "b" if version == "a" else "a"
            tr = it[f"tool_report_{version}"]
            audio = EXP_ROOT / it[f"audio_{version}"]
            fmts = FMT[phenom](tr, version)
            # W0.5 copying control: F1x = the stated conclusion for the WRONG
            # version. If the model still tracks truth -> reasoning; if it
            # follows the (wrong) stated conclusion -> copying.
            fmts["F1x_wrong_conclusion"] = FMT[phenom](it[f"tool_report_{other}"], other)["F1_verbatim_answer"]
            for fname, fstr in fmts.items():
                for with_audio in AUDIO_MODES:
                    cond = f"{version}__{fname}__{'audio' if with_audio else 'noaudio'}"
                    if cond in done:
                        continue
                    prompt = build_prompt(phenom, fstr, with_audio)
                    t0 = time.time()
                    try:
                        resp = gen(prompt, audio if with_audio else None)
                    except Exception as e:
                        resp = f"[GEN ERROR: {e!r}]"
                    rec["results"].append({
                        "condition": cond, "version": version, "format": fname,
                        "with_audio": with_audio, "prompt": prompt,
                        "ground_truth": it.get(f"ground_truth_{version}")
                        or it.get(f"answer_{version}") or f"version_{version}",
                        "raw_response": resp, "elapsed_s": round(time.time() - t0, 2)})
                    n += 1
            json.dump(rec, open(target, "w"), indent=1)
        if a.smoke:
            for r in rec["results"]:
                print("--", r["condition"]); print("  ", " ".join(r["raw_response"].split())[:200])
    print(f"done: {n} new generations -> {outdir}", flush=True)


if __name__ == "__main__":
    main()
