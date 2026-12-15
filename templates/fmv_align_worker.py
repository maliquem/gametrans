#!/usr/bin/env python3
"""gametrans FMV/Undub audio alignment worker (Demucs htdemucs + Whisper stable-ts + Silero VAD).

Never trust full-file LLM timestamp guesses or unwindowed forced alignment over long silent gaps.
Pipeline:
  1. separate: Demucs htdemucs -> 16 kHz mono WAV vocals (asserts |orig_dur - voc_dur| < 0.05s).
  2. scan:     Independent Whisper transcribe + Silero VAD spans (flags missing/hallucinated lines).
  3. align:    Block-windowed forced alignment (fp16 + LayerNorm fp32 for 6 GB GPUs) with raw-audio
               fallback on low-prob/short cues, VAD/RMS dead-silence trimming, readable padding,
               frame-gap overlap resolution, and optional suspect-clip slicing for quick audition.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

PUNCT_RE = re.compile(r"[\s、。！？「」『』・…―ー,.\-!?\u3000]+")
HALLUCINATIONS = (
    "ご視聴ありがとうございました",
    "おやすみなさい",
    "ありがとうございました",
    "チャンネル登録",
)


def norm_text(s: str) -> str:
    return PUNCT_RE.sub("", s).lower()


def atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def check_env() -> int:
    info: dict[str, object] = {"python": sys.executable, "ffmpeg": bool(shutil.which("ffmpeg"))}
    missing = []
    for mod in ("numpy", "torch", "torchaudio", "soundfile", "stable_whisper", "demucs"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    info["missing"] = missing
    if "torch" not in missing:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = bool(torch.cuda.is_available())
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    info["ok"] = len(missing) == 0
    print(json.dumps(info, ensure_ascii=False))
    return 0 if info["ok"] else 1


def read_audio_stereo_f32(path: Path, work_tmp: Path):
    """Read any audio file as float32 [N, C] + sample_rate, using ffmpeg fallback for non-soundfile formats."""
    import soundfile as sf

    if path.suffix.lower() in (".wav", ".flac", ".ogg", ".aiff", ".aif"):
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return data, sr
    if not shutil.which("ffmpeg"):
        raise RuntimeError(f"ffmpeg is required to decode non-WAV audio: {path}")
    work_tmp.mkdir(parents=True, exist_ok=True)
    dec = work_tmp / f"_dec_{path.stem}.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(path), "-c:a", "pcm_s16le", str(dec)],
        check=True,
    )
    data, sr = sf.read(str(dec), dtype="float32", always_2d=True)
    dec.unlink(missing_ok=True)
    return data, sr


def load_mono_16k(path: Path, work_tmp: Path):
    import numpy as np
    import torch
    import torchaudio

    data, sr = read_audio_stereo_f32(path, work_tmp)
    mono = torch.from_numpy(data.mean(axis=1))
    if sr != 16000:
        mono = torchaudio.functional.resample(mono, sr, 16000)
    return mono.numpy().astype(np.float32), data.shape[0] / float(sr)


def ensure_vocals(entries: list[dict], vocals_dir: Path, use_demucs: bool) -> dict[str, Path]:
    """Return {slug: 16k_mono_wav_path} (Demucs vocals when use_demucs=True, else raw mono 16k)."""
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio

    vocals_dir.mkdir(parents=True, exist_ok=True)
    out_paths: dict[str, Path] = {}
    todo = []
    for e in entries:
        slug = e["slug"]
        src = Path(e["audio_path"])
        suffix = "_vocals_16k.wav" if use_demucs else "_raw_16k.wav"
        dst = vocals_dir / f"{slug}{suffix}"
        out_paths[slug] = dst
        dur = float(e["duration_sec"])
        if dst.exists() and abs(sf.info(str(dst)).duration - dur) < 0.08:
            print(f"  [sep] {slug}: skip (cached)", file=sys.stderr, flush=True)
            continue
        todo.append((e, src, dst))
    if not todo:
        return out_paths

    if not use_demucs:
        for e, src, dst in todo:
            arr, orig_dur = load_mono_16k(src, vocals_dir)
            assert abs(len(arr) / 16000.0 - orig_dur) < 0.05, f"{e['slug']}: resample drift"
            sf.write(str(dst), np.clip(arr, -1.0, 1.0), 16000, subtype="PCM_16")
        return out_paths

    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[sep] loading htdemucs on {device}...", file=sys.stderr, flush=True)
    model = get_model("htdemucs").to(device).eval()
    voc_idx = model.sources.index("vocals")
    target_sr = model.samplerate

    for e, src, dst in todo:
        t0 = time.time()
        data, sr = read_audio_stereo_f32(src, vocals_dir)
        orig_dur = data.shape[0] / float(sr)
        if data.shape[1] == 1:
            data = np.repeat(data, 2, axis=1)
        elif data.shape[1] > 2:
            data = data[:, :2]
        wav = torch.from_numpy(data.T)
        if sr != target_sr:
            wav = torchaudio.functional.resample(wav, sr, target_sr)
        ref = wav.mean(0)
        mean, std = ref.mean(), ref.std() + 1e-8
        with torch.inference_mode():
            sources = apply_model(
                model,
                ((wav - mean) / std).unsqueeze(0),
                device=device,
                shifts=1,
                split=True,
                overlap=0.25,
                progress=False,
            )[0]
        voc = (sources[voc_idx].cpu() * std + mean).mean(0)
        voc16 = np.clip(torchaudio.functional.resample(voc, target_sr, 16000).numpy(), -1.0, 1.0)
        voc_dur = len(voc16) / 16000.0
        if abs(voc_dur - orig_dur) >= 0.05:
            raise RuntimeError(f"{e['slug']}: vocal drift {voc_dur:.3f}s vs {orig_dur:.3f}s")
        sf.write(str(dst), voc16, 16000, subtype="PCM_16")
        print(f"  [sep] {e['slug']}: {orig_dur:.2f}s ({time.time()-t0:.1f}s)", file=sys.stderr, flush=True)
        del wav, sources, voc, voc16
        if device == "cuda":
            torch.cuda.empty_cache()
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return out_paths


def load_whisper_fp16(model_name: str):
    """Load Whisper in fp16 on CUDA with LayerNorm in fp32 so large-v3 fits in 6 GB VRAM."""
    import stable_whisper
    import torch

    use_cuda = torch.cuda.is_available()
    print(f"[whisper] loading {model_name} (cuda={use_cuda})...", file=sys.stderr, flush=True)
    if use_cuda:
        # Avoid stable-ts cpu_preload upcasting fp16 weights to fp32 before moving to GPU.
        model = stable_whisper.load_model(model_name, device="cpu", cpu_preload=False)
        model.half()
        for m in model.modules():
            if isinstance(m, torch.nn.LayerNorm):
                m.float()
        model.to("cuda")
    else:
        model = stable_whisper.load_model(model_name, device="cpu")
    return model, use_cuda


def compute_vad_probs(wav, vad_model):
    import numpy as np
    import torch

    vad_model.reset_states()
    n = len(wav) // 512
    probs = np.empty(n, dtype=np.float32)
    frames = torch.from_numpy(wav[: n * 512]).view(n, 512)
    with torch.inference_mode():
        for i in range(n):
            probs[i] = float(vad_model(frames[i], 16000).item())
    return probs


def compute_rms_32ms(wav):
    import numpy as np

    n = len(wav) // 512
    if n <= 0:
        return np.zeros(1, dtype=np.float32)
    return np.sqrt(np.mean(wav[: n * 512].reshape(n, 512) ** 2, axis=1) + 1e-12)


def trim_silence(s: float, e: float, vad_p, rms, rms_thr: float) -> tuple[float, float]:
    import numpy as np

    dt = 512.0 / 16000.0
    i0 = max(0, int(np.floor(s / dt)))
    i1 = min(len(vad_p), max(i0 + 1, int(np.ceil(e / dt))))
    vp, rv = vad_p[i0:i1], rms[i0:i1]
    if len(vp) == 0 or (float(np.max(vp)) < 0.35 and float(np.max(rv)) < rms_thr * 1.5):
        return s, e
    idx = np.flatnonzero((vp >= 0.25) | (rv >= rms_thr))
    if len(idx) == 0:
        return s, e
    ns = max(s, (i0 + int(idx[0])) * dt)
    ne = min(e, (i0 + int(idx[-1]) + 1) * dt)
    return (ns, ne) if (ne - ns >= 0.15) else (s, e)


def cluster_segments(segs: list[dict], gap_s: float = 5.5) -> list[dict]:
    """Group non-hallucination Whisper segments separated by < gap_s into dialogue clusters."""
    good = [
        s for s in segs
        if s["no_speech_prob"] < 0.60 and not any(h in s["text"] for h in HALLUCINATIONS)
    ]
    clusters: list[dict] = []
    for s in good:
        if clusters and s["start"] - clusters[-1]["end"] < gap_s:
            clusters[-1]["end"] = max(clusters[-1]["end"], s["end"])
            clusters[-1]["text"] += " " + s["text"]
            clusters[-1]["segs"].append(s)
        else:
            clusters.append({"start": s["start"], "end": s["end"], "text": s["text"], "segs": [s]})
    return clusters


def plan_auto_blocks(
    cues: list[dict], tr_segs: list[dict], dur: float, gap_s: float = 5.5
) -> list[tuple[int, int, float, float, bool, bool]]:
    """Build (c_start_1b, c_end_1b, t_start, t_end, try_raw, relocated) blocks.

    Splits cues across long silent gaps so stable-ts never stalls at t=0, and relocates isolated
    blocks whose rough hint lands in pure silence onto the best uncovered Whisper cluster.
    """
    n = len(cues)
    if n == 0:
        return []
    clusters = cluster_segments(tr_segs, gap_s=gap_s)
    has_hints = any(float(c.get("end", 0.0)) > float(c.get("start", 0.0)) for c in cues)

    # Without any rough hints, use the merged Whisper speech span (or full audio if sparse/empty).
    if not has_hints:
        if not clusters:
            return [(1, n, 0.0, dur, True, False)]
        if len(clusters) == 1:
            cl = clusters[0]
            return [(1, n, max(0.0, cl["start"] - 2.5), min(dur, cl["end"] + 2.5), False, False)]
        # Match each cue sequentially onto the closest Whisper cluster by text similarity.
        # shortcut: monotonic greedy match by substring similarity; use --blocks for heavy distortion.
        assign: list[int] = []
        cursor = 0
        for c in cues:
            q = norm_text(c["source"])
            best_ci, best_sc = cursor, -1.0
            for ci in range(cursor, len(clusters)):
                sc = difflib.SequenceMatcher(None, q, norm_text(clusters[ci]["text"])).ratio()
                if q and q in norm_text(clusters[ci]["text"]):
                    sc += 0.5
                if sc > best_sc:
                    best_sc, best_ci = sc, ci
            cursor = best_ci
            assign.append(best_ci)
        blocks = []
        i = 0
        while i < n:
            j = i
            while j + 1 < n and assign[j + 1] == assign[i]:
                j += 1
            cl = clusters[assign[i]]
            short = any(len(norm_text(cues[k]["source"])) <= 6 for k in range(i, j + 1))
            blocks.append((i + 1, j + 1, max(0.0, cl["start"] - 2.5), min(dur, cl["end"] + 2.5), short, False))
            i = j + 1
        return blocks

    # With rough hints: group consecutive cues separated by < gap_s.
    groups: list[tuple[int, int]] = []
    g0 = 0
    for i in range(1, n):
        if float(cues[i].get("start", 0.0)) - float(cues[i - 1].get("end", 0.0)) >= gap_s:
            groups.append((g0, i - 1))
            g0 = i
    groups.append((g0, n - 1))

    blocks: list[tuple[int, int, float, float, bool, bool]] = []
    min_t = 0.0
    for gi, (a, b) in enumerate(groups):
        hs = float(cues[a].get("start", 0.0))
        he = float(cues[b].get("end", hs + 1.0))
        gtxt = norm_text("".join(cues[k]["source"] for k in range(a, b + 1)))
        # Collect Whisper clusters overlapping the hint (+/- 3s).
        hits = [cl for cl in clusters if min(cl["end"], he + 3.0) > max(cl["start"], hs - 3.0)]
        relocated = False
        if hits:
            ws = min(hs, hits[0]["start"]) - 2.0
            we = max(he, hits[-1]["end"]) + 2.0
        else:
            # Hint sits in silence: search for the best-matching cluster >= min_t.
            best_cl, best_sc = None, 0.25
            for cl in clusters:
                if cl["end"] < min_t - 1.0:
                    continue
                ct = norm_text(cl["text"])
                sc = difflib.SequenceMatcher(None, gtxt, ct).ratio()
                if gtxt and len(gtxt) >= 3 and gtxt in ct:
                    sc += 0.5
                if sc > best_sc:
                    best_sc, best_cl = sc, cl
            if best_cl is not None:
                ws, we, relocated = best_cl["start"] - 2.5, best_cl["end"] + 2.5, True
            else:
                ws, we = hs - 3.0, he + 3.0
        ws = max(0.0, min(ws, dur - 0.5))
        we = min(dur, max(we, ws + 1.0))
        # Also extend gently if a single large shift leaves the next cue's text inside the same cluster.
        if gi + 1 < len(groups) and hits:
            nxt_s = float(cues[groups[gi + 1][0]].get("start", dur))
            if we > nxt_s + 2.0:
                we = max(he + 1.5, nxt_s + 1.0)
        short = any(len(norm_text(cues[k]["source"])) <= 6 for k in range(a, b + 1)) or relocated
        blocks.append((a + 1, b + 1, round(ws, 2), round(we, 2), short, relocated))
        min_t = max(min_t, ws)
    return blocks


def run_align_slice(model, arr, lines: list[str], lang: str, use_cuda: bool):
    import numpy as np
    import torch

    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
        res = model.align(
            arr,
            "\n".join(lines),
            language=lang,
            original_split=True,
            regroup=False,
            vad=False,
            nonspeech_skip=None,
            suppress_silence=True,
            suppress_word_ts=True,
            fast_mode=False,
            verbose=None,
        )
    if res is None or len(res.segments) != len(lines):
        return None
    out = []
    for sg in res.segments:
        ws = list(sg.words) if hasattr(sg, "words") else []
        ps = [float(w.probability) for w in ws if w.probability is not None]
        valid = [w for w in ws if (w.end - w.start) > 0.005]
        s = float(valid[0].start) if valid else float(sg.start)
        e = float(valid[-1].end) if valid else float(sg.end)
        out.append((s, e, float(np.mean(ps)) if ps else 0.0))
    return out


def pad_and_resolve(cues: list[dict], dur: float, fps: float, pad_before: float, pad_after: float, min_gap_frames: int) -> None:
    if not cues or dur <= 0:
        return
    min_dur = min(0.15, dur / max(1, len(cues) * 2))
    gap = max(0.01, (min_gap_frames / max(fps, 1.0)) + 0.004)
    if len(cues) > 1 and (len(cues) * min_dur + (len(cues) - 1) * gap) > dur:
        gap = max(0.01, (dur - len(cues) * min_dur) / (len(cues) - 1))
    for c in cues:
        vs, ve = float(c["voice_start"]), float(c["voice_end"])
        fs = max(0.0, min(dur - min_dur, vs - pad_before))
        fe = min(dur, ve + pad_after)
        if fe - fs < 0.75:
            fe = min(dur, vs + 0.75, ve + 0.40)
        c["start"] = fs
        c["end"] = min(dur, max(fs + min_dur, fe))
    # Forward pass: resolve overlaps without pushing past dur.
    for a, b in zip(cues, cues[1:]):
        if a["end"] + gap > b["start"]:
            mid = 0.5 * (float(a["voice_end"]) + float(b["voice_start"]))
            a["end"] = max(a["start"] + min_dur, min(a["end"], mid - gap * 0.5))
            b["start"] = max(a["end"] + gap, min(float(b["voice_start"]), mid + gap * 0.5))
            b["end"] = min(dur, max(b["end"], b["start"] + min_dur))
    # Backward pass: pull back if cues bunched up against dur so start < end holds strictly.
    for i in range(len(cues) - 1, -1, -1):
        c = cues[i]
        cap = dur if i == len(cues) - 1 else cues[i + 1]["start"] - gap
        c["end"] = min(c["end"], cap)
        if c["start"] > c["end"] - min_dur:
            c["start"] = max(0.0, c["end"] - min_dur)
        if c["end"] <= c["start"]:
            c["end"] = min(dur, c["start"] + min_dur)
    for c in cues:
        c["start"] = round(c["start"], 2)
        c["end"] = round(min(dur, c["end"]), 2)


def slice_clip(src: Path, dst: Path, start_s: float, dur_s: float) -> bool:
    if not shutil.which("ffmpeg") or not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{start_s:.2f}", "-t", f"{max(0.5, dur_s):.2f}",
            "-i", str(src), "-ac", "1", "-ar", "16000", "-b:a", "64k", str(dst),
        ],
        check=True,
    )
    return True


def run_scan(entries: list[dict], voc_paths: dict[str, Path], model, lang: str, use_cuda: bool, model_name: str, scan_path: Path) -> dict:
    import torch

    scan_cache = json.loads(scan_path.read_text(encoding="utf-8")) if scan_path.exists() else {}
    for e in entries:
        slug = e["slug"]
        t0 = time.time()
        tr = model.transcribe(
            str(voc_paths[slug]),
            language=lang,
            vad=True,
            vad_threshold=0.35,
            word_timestamps=True,
            condition_on_previous_text=False,
            regroup=False,
            verbose=None,
            fp16=use_cuda,
        )
        segs = [
            {
                "start": round(float(s.start), 3),
                "end": round(float(s.end), 3),
                "text": s.text.strip(),
                "avg_logprob": round(float(getattr(s, "avg_logprob", 0.0) or 0.0), 3),
                "no_speech_prob": round(float(getattr(s, "no_speech_prob", 0.0) or 0.0), 3),
            }
            for s in tr.segments
            if s.text.strip()
        ]
        scan_cache[slug] = {"model": model_name, "lang": lang, "segs": segs}
        atomic_write_json(scan_path, scan_cache)
        print(f"  [scan] {slug}: {len(segs)} segs ({time.time()-t0:.1f}s)", file=sys.stderr, flush=True)
        if use_cuda:
            torch.cuda.empty_cache()
    return scan_cache


def draft_cues_from_scan(slug: str, tr_segs: list[dict]) -> list[dict]:
    draft = [
        s for s in tr_segs
        if s["no_speech_prob"] < 0.55 and not any(h in s["text"] for h in HALLUCINATIONS)
    ]
    return [
        {
            "line_id": f"FMV_{slug.upper()}_{i:03d}",
            "speaker": "",
            "source": s["text"],
            "start": s["start"],
            "end": s["end"],
        }
        for i, s in enumerate(draft, 1)
    ]


def align_entry(
    e: dict, voc_path: Path, tr_segs: list[dict], custom_blocks: dict,
    model, vad_model, use_cuda: bool, args, work_dir: Path, suspect_dir: Path,
) -> tuple[dict, dict]:
    import numpy as np
    import soundfile as sf

    slug = e["slug"]
    dur = float(e["duration_sec"])
    fps = float(e.get("fps", 15.0))
    voc, sr = sf.read(str(voc_path), dtype="float32")
    if voc.ndim > 1:
        voc = voc.mean(axis=1)
    assert sr == 16000
    raw16 = None
    vad_p = compute_vad_probs(voc, vad_model)
    rms = compute_rms_32ms(voc)
    rms_thr = max(0.015, float(np.percentile(rms, 25)) * 3.0, float(np.percentile(rms, 95)) * 0.14)

    cues = list(e.get("cues", [])) or draft_cues_from_scan(slug, tr_segs)
    if slug in custom_blocks:
        blocks = [
            (int(b[0]), int(b[1]), float(b[2]), float(b[3]), bool(b[4]) if len(b) > 4 else False, False)
            for b in custom_blocks[slug]
        ]
        covered = [k for cs, ce, *_ in blocks for k in range(cs, ce + 1)]
        if covered != list(range(1, len(cues) + 1)):
            raise RuntimeError(f"{slug}: custom blocks must cover cues 1..{len(cues)} exactly once")
    else:
        blocks = plan_auto_blocks(cues, tr_segs, dur)

    aligned_out: list[dict] = []
    dt = 512.0 / 16000.0
    for cs, ce, ts, te, try_raw, relocated in blocks:
        i0, i1 = max(0, int(round(ts * 16000))), min(len(voc), int(round(te * 16000)))
        lines = [re.sub(r"\s+", " ", cues[k - 1]["source"]).strip() for k in range(cs, ce + 1)]
        al_voc = run_align_slice(model, voc[i0:i1], lines, args.lang, use_cuda)
        pv = float(np.mean([x[2] for x in al_voc])) if al_voc else -1.0
        chosen, src_kind = al_voc, "voc"
        if (try_raw or pv < 0.35 or al_voc is None) and not args.no_demucs:
            if raw16 is None:
                raw16, _ = load_mono_16k(Path(e["audio_path"]), work_dir)
            al_raw = run_align_slice(model, raw16[i0:i1], lines, args.lang, use_cuda)
            pr = float(np.mean([x[2] for x in al_raw])) if al_raw else -1.0
            if al_raw is not None and (pr > pv + 0.08 or al_voc is None):
                chosen, src_kind = al_raw, "raw"
        if chosen is None:
            step = (te - ts) / max(1, len(lines))
            chosen = [(j * step, (j + 1) * step, 0.0) for j in range(len(lines))]
            src_kind = "fallback"

        for off, k in enumerate(range(cs, ce + 1)):
            rs, re_, prob = chosen[off]
            abs_s, abs_e = ts + rs, ts + re_
            vs, ve = trim_silence(abs_s, abs_e, vad_p, rms, rms_thr) if src_kind == "voc" else (abs_s, abs_e)
            fi0 = max(0, int(np.floor(vs / dt)))
            fi1 = min(len(vad_p), max(fi0 + 1, int(np.ceil(ve / dt))))
            pk_vad = float(np.max(vad_p[fi0:fi1])) if fi1 > fi0 else 0.0
            pk_rms = float(np.max(rms[fi0:fi1])) if fi1 > fi0 else 0.0
            oc = cues[k - 1]
            flags = [
                f for cond, f in (
                    (src_kind == "fallback", "FALLBACK"),
                    (prob < 0.30, "LOW_PROB"),
                    (pk_vad < 0.35 and pk_rms < rms_thr, "WEAK_VOC"),
                    (ve - vs < 0.22 or ve - vs > 6.5, "ODD_DUR"),
                    (src_kind == "raw", "RAW_AUDIO"),
                    (relocated, "RELOCATED"),
                ) if cond
            ]
            aligned_out.append({
                "line_id": oc.get("line_id") or f"FMV_{slug.upper()}_{k:03d}",
                "speaker": oc.get("speaker", ""),
                "source": oc["source"],
                "old_start": float(oc.get("start", 0.0)),
                "old_end": float(oc.get("end", 0.0)),
                "voice_start": round(vs, 3),
                "voice_end": round(ve, 3),
                "src": src_kind,
                "prob": round(prob, 3),
                "pk_vad": round(pk_vad, 3),
                "pk_rms": round(pk_rms, 4),
                "flags": flags,
            })

    pad_and_resolve(aligned_out, dur, fps, args.pad_before, args.pad_after, args.min_gap_frames)
    suspect_n, max_d = 0, 0.0
    for c in aligned_out:
        d = max(abs(c["start"] - c["old_start"]), abs(c["end"] - c["old_end"]))
        max_d = max(max_d, d)
        if c["old_end"] > c["old_start"] and d >= 2.0:
            c["flags"].append("BIG_SHIFT")
        if any(f in c["flags"] for f in ("FALLBACK", "LOW_PROB", "WEAK_VOC", "ODD_DUR", "RELOCATED")):
            suspect_n += 1
            if args.slice_suspects:
                cs_t = max(0.0, round(c["start"] - 1.5, 1))
                cd = min(dur - cs_t, (c["end"] - cs_t) + 1.5)
                slice_clip(Path(e["audio_path"]), suspect_dir / f"{c['line_id']}_t{cs_t:.1f}.mp3", cs_t, cd)
                if e.get("ref_audio_path"):
                    slice_clip(Path(e["ref_audio_path"]), suspect_dir / f"{c['line_id']}_ref_t{cs_t:.1f}.mp3", cs_t, cd)

    uncovered = [
        s for s in tr_segs
        if s["no_speech_prob"] < 0.55
        and s["avg_logprob"] > -2.5
        and not any(h in s["text"] for h in HALLUCINATIONS)
        and all(min(s["end"], c["end"] + 0.35) <= max(s["start"], c["start"] - 0.35) for c in aligned_out)
    ]
    entry_res = {"cues": aligned_out, "uncovered_segments": uncovered, "max_delta_sec": round(max_d, 2), "suspect_count": suspect_n}
    summary = {"slug": slug, "cues": len(aligned_out), "max_delta_sec": round(max_d, 2), "suspect": suspect_n, "uncovered": len(uncovered)}
    print(f"  [align] {slug}: {len(aligned_out)} cues, max|d|={max_d:.1f}s, suspect={suspect_n}, uncovered={len(uncovered)}", file=sys.stderr, flush=True)
    return entry_res, summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--work-dir", type=Path)
    ap.add_argument("--mode", choices=["separate", "scan", "align", "all"], default="all")
    ap.add_argument("--model", default="large-v3")
    ap.add_argument("--lang", default="ja")
    ap.add_argument("--slugs", default="")
    ap.add_argument("--blocks", type=Path)
    ap.add_argument("--no-demucs", action="store_true")
    ap.add_argument("--pad-before", type=float, default=0.08)
    ap.add_argument("--pad-after", type=float, default=0.18)
    ap.add_argument("--min-gap-frames", type=int, default=1)
    ap.add_argument("--slice-suspects", action="store_true")
    args = ap.parse_args()

    if args.check:
        return check_env()
    if not args.manifest or not args.work_dir:
        ap.error("--manifest and --work-dir are required")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    wanted = {s.strip() for s in args.slugs.split(",") if s.strip()}
    entries = [e for e in manifest["fmvs"] if not wanted or e["slug"] in wanted]
    if not entries:
        raise SystemExit("No matching FMV entries in manifest")

    work_dir = args.work_dir
    vocals_dir = work_dir / "vocals"
    scan_path = work_dir / "scan_cache.json"
    result_path = work_dir / "align_result.json"
    suspect_dir = work_dir / "suspect_clips"
    custom_blocks = json.loads(args.blocks.read_text(encoding="utf-8")) if (args.blocks and args.blocks.exists()) else {}

    voc_paths = ensure_vocals(entries, vocals_dir, use_demucs=not args.no_demucs)
    if args.mode == "separate":
        print(json.dumps({"ok": True, "mode": "separate", "count": len(voc_paths)}))
        return 0

    import torch

    model, use_cuda = load_whisper_fp16(args.model)
    vad_model, _ = torch.hub.load("snakers4/silero-vad", "silero_vad", verbose=False)

    if args.mode in ("scan", "all"):
        scan_cache = run_scan(entries, voc_paths, model, args.lang, use_cuda, args.model, scan_path)
        if args.mode == "scan":
            print(json.dumps({"ok": True, "mode": "scan", "scan_path": str(scan_path)}))
            return 0
    else:
        scan_cache = json.loads(scan_path.read_text(encoding="utf-8")) if scan_path.exists() else {}

    results = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else {"fmvs": {}}
    suspect_total = 0
    uncovered_total = 0
    summary_fmvs = []
    for e in entries:
        tr_segs = scan_cache.get(e["slug"], {}).get("segs", [])
        entry_res, summary = align_entry(
            e, voc_paths[e["slug"]], tr_segs, custom_blocks,
            model, vad_model, use_cuda, args, work_dir, suspect_dir,
        )
        results["fmvs"][e["slug"]] = entry_res
        atomic_write_json(result_path, results)
        suspect_total += summary["suspect"]
        uncovered_total += summary["uncovered"]
        summary_fmvs.append(summary)
        if use_cuda:
            torch.cuda.empty_cache()

    print(json.dumps({
        "ok": True,
        "mode": args.mode,
        "model": args.model,
        "result_path": str(result_path),
        "suspect_clips_dir": str(suspect_dir) if (args.slice_suspects and suspect_total > 0) else None,
        "suspect_total": suspect_total,
        "uncovered_total": uncovered_total,
        "fmvs": summary_fmvs,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
