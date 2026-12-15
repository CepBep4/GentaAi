#!/usr/bin/env python3
"""Локальный HTTP-сервис T-One для genta listen_dialog.

Держит два CUDA worker'а (L∥R) и отдаёт ролевой диалог по track_id / пути к аудио.

  /mnt/data/NAST3/tAnalyze/results/gpu_contention_smoke/.venv-tone/bin/python \\
    /mnt/data/NAST3/genta/scripts/tone_listen_server.py --port 8011
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np

ROOT = Path("/mnt/data/NAST3")
SMOKE = ROOT / "tAnalyze" / "results" / "gpu_contention_smoke"
TONE_SRC = SMOKE / "T-one"
DEFAULT_RESULTS = ROOT / "sync" / "data" / "results"

os.environ.setdefault("HF_HOME", str(SMOKE / "hf_cache"))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(SMOKE / "hf_cache" / "hub"))

_NV = Path("/mnt/data/ai_server/.venv/lib/python3.12/site-packages/nvidia")
_EXTRA = [
    str(_NV / "cudnn" / "lib"),
    str(_NV / "cublas" / "lib"),
    str(_NV / "cuda_runtime" / "lib"),
    str(_NV / "cufft" / "lib"),
    str(_NV / "curand" / "lib"),
    "/usr/local/cuda/lib64",
    "/usr/local/lib/ollama/cuda_v12",
    "/usr/lib/x86_64-linux-gnu",
]
os.environ["LD_LIBRARY_PATH"] = ":".join(_EXTRA + [os.environ.get("LD_LIBRARY_PATH", "")])

if str(TONE_SRC) not in sys.path:
    sys.path.insert(0, str(TONE_SRC))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("tone_listen")


def patch_ort_cuda() -> None:
    import onnxruntime as ort
    from tone import onnx_wrapper

    def from_local(cls, model_path):  # noqa: ANN001
        sess = ort.InferenceSession(
            str(model_path),
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        return cls(sess)

    onnx_wrapper.StreamingCTCModel.from_local = classmethod(from_local)  # type: ignore[method-assign]


def make_pipeline():
    from tone import StreamingCTCPipeline
    from tone.decoder import DecoderType

    return StreamingCTCPipeline.from_hugging_face(decoder_type=DecoderType.GREEDY)


def _channel_stats(arr: np.ndarray) -> dict[str, float]:
    if arr.size == 0:
        return {
            "mean_abs": 0.0,
            "peak": 0.0,
            "rms": 0.0,
            "silent_pct": 100.0,
        }
    abs_arr = np.abs(arr.astype(np.float64))
    silent = float(np.mean(abs_arr < 30.0) * 100.0)
    return {
        "mean_abs": round(float(np.mean(abs_arr)), 2),
        "peak": round(float(np.max(abs_arr)), 2),
        "rms": round(float(np.sqrt(np.mean(np.square(arr.astype(np.float64))))), 2),
        "silent_pct": round(silent, 1),
    }


def analyze_channels(
    left: np.ndarray,
    right: np.ndarray | None,
    *,
    mode: str,
    duration_s: float,
    path: Path,
) -> dict[str, Any]:
    stats_l = _channel_stats(left)
    stats_r = _channel_stats(right) if right is not None else None
    warnings: list[str] = []
    suggestions: list[dict[str, Any]] = []

    if duration_s < 1.0:
        warnings.append("very_short_audio")
    if mode == "mono":
        warnings.append("mono_or_one_channel_quiet")
        suggestions.append(
            {
                "reason": "Запись как mono — роли по каналам недоступны",
                "args": {"gain": 2.0},
            }
        )
    if stats_l["mean_abs"] < 40:
        warnings.append("quiet_L")
        suggestions.append({"reason": "Тихий канал L", "args": {"gain": 3.0, "focus": "L"}})
    if stats_r is not None and stats_r["mean_abs"] < 40:
        warnings.append("quiet_R")
        suggestions.append({"reason": "Тихий канал R", "args": {"gain": 3.0, "focus": "R"}})
    if stats_r is not None and stats_l["mean_abs"] > 0 and stats_r["mean_abs"] > 0:
        ratio = max(stats_l["mean_abs"], stats_r["mean_abs"]) / max(
            1.0, min(stats_l["mean_abs"], stats_r["mean_abs"])
        )
        if ratio >= 4.0:
            warnings.append("channel_imbalance")
            suggestions.append(
                {
                    "reason": "Сильный дисбаланс L/R — попробуй swap или gain",
                    "args": {"swap_channels": True},
                }
            )
    if stats_l["peak"] >= 32000 or (stats_r and stats_r["peak"] >= 32000):
        warnings.append("possible_clipping")

    # Всегда полезный запасной вариант при неясности текста / шуме.
    suggestions.append(
        {
            "reason": "Фон/шум мешает — убери шум и усили",
            "args": {"denoise": True, "gain": 2.0},
        }
    )
    suggestions.append(
        {
            "reason": "Неясный фрагмент — переслушай кусок без шума",
            "args": {
                "start_s": 0,
                "end_s": min(20.0, round(duration_s, 1)),
                "denoise": True,
                "gain": 2.0,
            },
        }
    )
    suggestions.append(
        {
            "reason": "Если роли/каналы кажутся перепутанными — swap_channels",
            "args": {"swap_channels": True},
        }
    )
    suggestions.append(
        {
            "reason": "Гул/низкий фон — highpass; шипение — lowpass",
            "args": {"highpass_hz": 120, "lowpass_hz": 3400, "normalize": True},
        }
    )
    suggestions.append(
        {
            "reason": "Быстрый пресет очистки речи",
            "args": {"fix": True, "gain": 1.5},
        }
    )

    return {
        "duration_s": round(duration_s, 3),
        "sample_rate": 8000,
        "mode": mode,
        "file_bytes": path.stat().st_size if path.is_file() else None,
        "L": stats_l,
        "R": stats_r,
        "warnings": warnings,
        "audio_tools": [
            "denoise",
            "highpass_hz",
            "lowpass_hz",
            "normalize",
            "preemph",
            "gain",
            "swap_channels",
            "focus",
            "start_s/end_s",
            "fix",
        ],
        "relisten_suggestions": suggestions[:6],
    }


def _parse_denoise(value: Any) -> float:
    """0 = off; 0.5 mild; 1.0 medium; 1.5 strong. true→1.0."""
    if value is None or value is False or value == "":
        return 0.0
    if value is True:
        return 1.0
    raw = str(value).strip().lower()
    if raw in {"0", "false", "off", "no", "none"}:
        return 0.0
    if raw in {"1", "true", "yes", "on", "medium", "med"}:
        return 1.0
    if raw in {"mild", "light", "soft"}:
        return 0.55
    if raw in {"strong", "hard", "aggressive"}:
        return 1.55
    try:
        return max(0.0, min(float(raw), 2.5))
    except (TypeError, ValueError):
        return 0.0


def denoise_channel(arr: np.ndarray, *, strength: float = 1.0, sr: int = 8000) -> np.ndarray:
    """Spectral gate: оценка шума по тихим кадрам + вычитание спектра (numpy-only)."""
    if strength <= 0 or arr.size < sr // 4:
        return arr
    x = arr.astype(np.float64)
    n_fft = 512
    hop = 128
    if x.size < n_fft:
        return arr
    window = np.hanning(n_fft)
    # pad for overlap-add
    pad = (-(x.size - n_fft) % hop) % hop
    if pad:
        x = np.pad(x, (0, pad))
    frames = 1 + (x.size - n_fft) // hop
    # STFT magnitudes
    specs = np.empty((frames, n_fft // 2 + 1), dtype=np.float64)
    phases = np.empty((frames, n_fft // 2 + 1), dtype=np.complex128)
    energies = np.empty(frames, dtype=np.float64)
    for i in range(frames):
        start = i * hop
        frame = x[start : start + n_fft] * window
        spectrum = np.fft.rfft(frame)
        mag = np.abs(spectrum)
        specs[i] = mag
        phases[i] = spectrum
        energies[i] = float(np.mean(mag * mag))

    # noise = median of quietest ~15% frames (stable vs min)
    k = max(1, int(frames * 0.15))
    quiet_idx = np.argpartition(energies, k - 1)[:k]
    noise = np.median(specs[quiet_idx], axis=0)
    noise = np.maximum(noise, 1e-6)

    # oversubtract + spectral floor
    alpha = 1.0 + 1.2 * strength  # how hard to subtract
    beta = max(0.02, 0.12 / (0.5 + strength))  # residual noise floor
    out = np.zeros(x.size, dtype=np.float64)
    win_sum = np.zeros(x.size, dtype=np.float64)
    for i in range(frames):
        start = i * hop
        mag = specs[i]
        mask = 1.0 - alpha * (noise / np.maximum(mag, 1e-6))
        mask = np.clip(mask, beta, 1.0)
        cleaned = mag * mask
        # mild high-bin hiss cut when strong
        if strength >= 1.2:
            cleaned[-cleaned.size // 5 :] *= 0.85
        frame = np.fft.irfft(cleaned * np.exp(1j * np.angle(phases[i])), n=n_fft)
        out[start : start + n_fft] += frame * window
        win_sum[start : start + n_fft] += window * window
    win_sum = np.maximum(win_sum, 1e-8)
    y = out / win_sum
    y = y[: arr.size]
    # keep original peak scale roughly
    peak_in = float(np.max(np.abs(arr))) or 1.0
    peak_out = float(np.max(np.abs(y))) or 1.0
    y *= peak_in / peak_out
    return np.clip(y, -32768, 32767).astype(np.int32)


def highpass_channel(arr: np.ndarray, cutoff_hz: float, *, sr: int = 8000) -> np.ndarray:
    """Однополюсный HPF — убрать гул/низкий фон."""
    if cutoff_hz <= 0 or arr.size < 8:
        return arr
    fc = min(float(cutoff_hz), sr * 0.45)
    # y[n] = α (y[n-1] + x[n] - x[n-1])
    rc = 1.0 / (2.0 * np.pi * fc)
    dt = 1.0 / sr
    alpha = rc / (rc + dt)
    x = arr.astype(np.float64)
    y = np.empty_like(x)
    y[0] = x[0]
    for i in range(1, x.size):
        y[i] = alpha * (y[i - 1] + x[i] - x[i - 1])
    return np.clip(y, -32768, 32767).astype(np.int32)


def lowpass_channel(arr: np.ndarray, cutoff_hz: float, *, sr: int = 8000) -> np.ndarray:
    """Однополюсный LPF — убрать шипение/верх."""
    if cutoff_hz <= 0 or arr.size < 8:
        return arr
    fc = min(float(cutoff_hz), sr * 0.45)
    rc = 1.0 / (2.0 * np.pi * fc)
    dt = 1.0 / sr
    alpha = dt / (rc + dt)
    x = arr.astype(np.float64)
    y = np.empty_like(x)
    y[0] = x[0]
    for i in range(1, x.size):
        y[i] = y[i - 1] + alpha * (x[i] - y[i - 1])
    return np.clip(y, -32768, 32767).astype(np.int32)


def normalize_channel(arr: np.ndarray, *, target_peak: float = 12000.0) -> np.ndarray:
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak < 50:
        return arr
    scale = target_peak / peak
    scale = max(0.5, min(scale, 8.0))
    return np.clip(arr.astype(np.float64) * scale, -32768, 32767).astype(np.int32)


def preemph_channel(arr: np.ndarray, coef: float = 0.97) -> np.ndarray:
    """Speech pre-emphasis — чуть поднять согласные."""
    if arr.size < 2:
        return arr
    x = arr.astype(np.float64)
    y = np.empty_like(x)
    y[0] = x[0]
    y[1:] = x[1:] - float(coef) * x[:-1]
    return np.clip(y, -32768, 32767).astype(np.int32)


def apply_audio_options(
    left: np.ndarray,
    right: np.ndarray | None,
    *,
    swap_channels: bool = False,
    gain: float = 1.0,
    start_s: float | None = None,
    end_s: float | None = None,
    focus: str = "both",
    denoise: Any = False,
    highpass_hz: float | None = None,
    lowpass_hz: float | None = None,
    normalize: bool = False,
    preemph: bool = False,
    fix: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, float, str, dict[str, Any]]:
    """Набор правок перед ASR. fix=true → denoise+highpass+normalize пресет."""
    denoise_s = _parse_denoise(denoise)
    hp = float(highpass_hz) if highpass_hz not in (None, "") else 0.0
    lp = float(lowpass_hz) if lowpass_hz not in (None, "") else 0.0
    if fix:
        denoise_s = max(denoise_s, 1.0)
        if hp <= 0:
            hp = 120.0
        normalize = True

    opts_applied: dict[str, Any] = {
        "swap_channels": bool(swap_channels),
        "gain": float(gain),
        "start_s": start_s,
        "end_s": end_s,
        "focus": focus,
        "denoise": denoise_s,
        "highpass_hz": hp or None,
        "lowpass_hz": lp or None,
        "normalize": bool(normalize),
        "preemph": bool(preemph),
        "fix": bool(fix),
    }
    l_arr = left
    r_arr = right
    if swap_channels and r_arr is not None:
        l_arr, r_arr = r_arr, l_arr

    sr = 8000
    n = len(l_arr)
    i0 = 0
    i1 = n
    if start_s is not None:
        i0 = max(0, int(float(start_s) * sr))
    if end_s is not None:
        i1 = min(n, int(float(end_s) * sr))
    if i1 <= i0:
        i0, i1 = 0, n
    l_arr = l_arr[i0:i1]
    if r_arr is not None:
        r_arr = r_arr[i0:i1]

    def _pipeline(ch: np.ndarray) -> np.ndarray:
        out = ch
        if denoise_s > 0:
            out = denoise_channel(out, strength=denoise_s, sr=sr)
        if hp > 0:
            out = highpass_channel(out, hp, sr=sr)
        if lp > 0:
            out = lowpass_channel(out, lp, sr=sr)
        if preemph:
            out = preemph_channel(out)
        if normalize:
            out = normalize_channel(out)
        return out

    l_arr = _pipeline(l_arr)
    if r_arr is not None:
        r_arr = _pipeline(r_arr)

    g = float(gain) if gain and gain > 0 else 1.0
    g = max(0.25, min(g, 8.0))
    if abs(g - 1.0) > 1e-6:
        l_arr = np.clip(l_arr.astype(np.float64) * g, -32768, 32767).astype(np.int32)
        if r_arr is not None:
            r_arr = np.clip(r_arr.astype(np.float64) * g, -32768, 32767).astype(np.int32)
    opts_applied["gain"] = g
    opts_applied["denoise"] = denoise_s

    focus_norm = str(focus or "both").strip().lower()
    mode = "stereo" if r_arr is not None else "mono"
    if focus_norm in {"l", "left"}:
        r_arr = None
        mode = "mono"
        opts_applied["focus"] = "L"
    elif focus_norm in {"r", "right"}:
        if r_arr is not None:
            l_arr = r_arr
        r_arr = None
        mode = "mono"
        opts_applied["focus"] = "R"
    elif focus_norm in {"mix", "mono_mix", "mono"}:
        if r_arr is not None:
            mixed = ((l_arr.astype(np.int64) + r_arr.astype(np.int64)) // 2).astype(np.int32)
            l_arr = mixed
            r_arr = None
        mode = "mono"
        opts_applied["focus"] = "mix"
    else:
        opts_applied["focus"] = "both"

    dur = len(l_arr) / float(sr)
    return l_arr, r_arr, dur, mode, opts_applied


def split_audio(path: Path) -> tuple[np.ndarray, np.ndarray | None, float, str]:
    import miniaudio

    stereo = miniaudio.decode_file(str(path), nchannels=2, sample_rate=8000)
    arr2 = np.asarray(stereo.samples, dtype=np.int16).reshape(-1)
    if arr2.size >= 2:
        left = arr2[0::2].astype(np.int32)
        right = arr2[1::2].astype(np.int32)
        # Heuristic: if one channel is almost silent, treat as mono.
        if float(np.mean(np.abs(left))) > 20 and float(np.mean(np.abs(right))) > 20:
            return left, right, len(left) / 8000.0, "stereo"
    mono = miniaudio.decode_file(str(path), nchannels=1, sample_rate=8000)
    arr1 = np.asarray(mono.samples, dtype=np.int16).reshape(-1).astype(np.int32)
    return arr1, None, len(arr1) / 8000.0, "mono"


def _fmt_ts(seconds: float) -> str:
    total = max(0.0, float(seconds))
    mm = int(total // 60)
    ss = total - mm * 60
    return f"{mm:02d}:{ss:04.1f}"


def phrases_to_turns(
    left_items: list[dict],
    right_items: list[dict] | None,
) -> tuple[str, list[dict[str, Any]]]:
    """Каналы L/R с таймстемпами; роли не назначаем — решает агент по смыслу."""
    turns: list[dict[str, Any]] = []
    for p in left_items:
        t = (p.get("text") or "").strip()
        if not t:
            continue
        turns.append(
            {
                "start_s": round(float(p["start_time"]), 3),
                "end_s": round(float(p.get("end_time") or p["start_time"]), 3),
                "channel": "L",
                "text": t,
            }
        )
    if right_items is not None:
        for p in right_items:
            t = (p.get("text") or "").strip()
            if not t:
                continue
            turns.append(
                {
                    "start_s": round(float(p["start_time"]), 3),
                    "end_s": round(float(p.get("end_time") or p["start_time"]), 3),
                    "channel": "R",
                    "text": t,
                }
            )
    else:
        for item in turns:
            item["channel"] = "M"

    turns.sort(key=lambda x: (float(x["start_s"]), 0 if x["channel"] == "R" else 1))
    lines = [
        f"[{_fmt_ts(item['start_s'])}] {item['channel']}: {item['text']}"
        for item in turns
    ]
    text = "\n".join(lines) + ("\n" if lines else "")
    return text, turns


def _channel_worker(in_q: mp.Queue, out_q: mp.Queue, name: str) -> None:
    if str(TONE_SRC) not in sys.path:
        sys.path.insert(0, str(TONE_SRC))
    os.environ["LD_LIBRARY_PATH"] = ":".join(_EXTRA + [os.environ.get("LD_LIBRARY_PATH", "")])
    os.environ.setdefault("HF_HOME", str(SMOKE / "hf_cache"))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(SMOKE / "hf_cache" / "hub"))
    patch_ort_cuda()
    t0 = time.perf_counter()
    pipeline = make_pipeline()
    out_q.put({"type": "ready", "name": name, "init_s": round(time.perf_counter() - t0, 3)})
    while True:
        job = in_q.get()
        if job is None:
            break
        job_id = job["id"]
        audio = job["audio"]
        t1 = time.perf_counter()
        try:
            phrases = pipeline.forward_offline(audio)
            items = [
                {
                    "text": p.text,
                    "start_time": float(p.start_time),
                    "end_time": float(p.end_time),
                }
                for p in phrases
            ]
            out_q.put(
                {
                    "type": "result",
                    "id": job_id,
                    "name": name,
                    "ok": True,
                    "elapsed_s": round(time.perf_counter() - t1, 3),
                    "phrases": items,
                }
            )
        except Exception as exc:
            out_q.put(
                {
                    "type": "result",
                    "id": job_id,
                    "name": name,
                    "ok": False,
                    "elapsed_s": round(time.perf_counter() - t1, 3),
                    "error": str(exc),
                    "phrases": [],
                }
            )


class ToneEngine:
    def __init__(self) -> None:
        self.left_q: mp.Queue = mp.Queue()
        self.right_q: mp.Queue = mp.Queue()
        self.out_q: mp.Queue = mp.Queue()
        self.left_p = mp.Process(target=_channel_worker, args=(self.left_q, self.out_q, "L"), daemon=True)
        self.right_p = mp.Process(target=_channel_worker, args=(self.right_q, self.out_q, "R"), daemon=True)
        self.left_p.start()
        self.right_p.start()
        ready = set()
        while len(ready) < 2:
            msg = self.out_q.get(timeout=180)
            if msg.get("type") == "ready":
                ready.add(msg.get("name"))
                log.info("worker %s ready in %ss", msg.get("name"), msg.get("init_s"))

    def transcribe_file(
        self,
        audio_path: Path,
        *,
        swap_channels: bool = False,
        gain: float = 1.0,
        start_s: float | None = None,
        end_s: float | None = None,
        focus: str = "both",
        denoise: Any = False,
        highpass_hz: float | None = None,
        lowpass_hz: float | None = None,
        normalize: bool = False,
        preemph: bool = False,
        fix: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        left0, right0, dur0, mode0 = split_audio(audio_path)
        audio_info = analyze_channels(left0, right0, mode=mode0, duration_s=dur0, path=audio_path)

        left, right, dur, mode, opts = apply_audio_options(
            left0,
            right0,
            swap_channels=swap_channels,
            gain=gain,
            start_s=start_s,
            end_s=end_s,
            focus=focus,
            denoise=denoise,
            highpass_hz=highpass_hz,
            lowpass_hz=lowpass_hz,
            normalize=normalize,
            preemph=preemph,
            fix=fix,
        )

        job_id = f"{audio_path.name}-{time.time_ns()}"
        if mode == "stereo" and right is not None:
            self.left_q.put({"id": job_id, "audio": left})
            self.right_q.put({"id": job_id, "audio": right})
            need = {"L", "R"}
        else:
            self.left_q.put({"id": job_id, "audio": left})
            need = {"L"}

        got: dict[str, Any] = {}
        while set(got) != need:
            msg = self.out_q.get(timeout=300)
            if msg.get("type") != "result" or msg.get("id") != job_id:
                continue
            got[msg["name"]] = msg

        if not all(got[name].get("ok") for name in need):
            return {
                "ok": False,
                "error": f"T-One failed: {got}",
                "mode": mode,
                "audio": audio_info,
                "options": opts,
                "audio_duration_s": round(dur, 3),
            }

        # Для focus L/R после slice канал в turns пометим как M, если mono;
        # при focus=L/R сохраним метку исходного фокуса.
        text, turns = phrases_to_turns(
            got["L"]["phrases"],
            got["R"]["phrases"] if mode == "stereo" else None,
        )
        focus_label = str(opts.get("focus") or "both")
        if mode != "stereo" and focus_label in {"L", "R"}:
            for item in turns:
                item["channel"] = focus_label
            text = "\n".join(
                f"[{_fmt_ts(item['start_s'])}] {item['channel']}: {item['text']}"
                for item in turns
            ) + ("\n" if turns else "")
            # Сдвиг таймстемпов относительно start_s исходного файла.
        offset = float(opts.get("start_s") or 0.0) if opts.get("start_s") is not None else 0.0
        if offset > 0:
            for item in turns:
                item["start_s"] = round(float(item["start_s"]) + offset, 3)
                item["end_s"] = round(float(item["end_s"]) + offset, 3)
            text = "\n".join(
                f"[{_fmt_ts(item['start_s'])}] {item['channel']}: {item['text']}"
                for item in turns
            ) + ("\n" if turns else "")

        return {
            "ok": True,
            "transcript": text,
            "turns": turns,
            "turn_count": len(turns),
            "mode": "L||R" if mode == "stereo" else "mono",
            "engine": "t-one",
            "channels": (
                {"L": "channel_L", "R": "channel_R"}
                if mode == "stereo"
                else {"M": "mono"}
            ),
            "audio": audio_info,
            "options": opts,
            "audio_duration_s": round(dur, 3),
            "source_duration_s": round(dur0, 3),
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "left_s": got["L"]["elapsed_s"],
            "right_s": got.get("R", {}).get("elapsed_s"),
        }

    def close(self) -> None:
        self.left_q.put(None)
        self.right_q.put(None)


def resolve_audio(track_id: str, results_dir: Path) -> Path | None:
    tid = track_id.strip()
    for name in ("audio.mp3", "audio.wav", "audio.m4a", "audio.ogg"):
        path = results_dir / tid / name
        if path.is_file() and path.stat().st_size > 0:
            return path
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8011)
    ap.add_argument("--results-dir", default=str(DEFAULT_RESULTS))
    args = ap.parse_args()
    results_dir = Path(args.results_dir)
    engine = ToneEngine()

    class Handler(BaseHTTPRequestHandler):
        def _json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, fmt: str, *a: Any) -> None:  # noqa: A003
            log.info("%s - %s", self.address_string(), fmt % a)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/health":
                self._json(200, {"ok": True, "service": "tone-listen", "results_dir": str(results_dir)})
                return
            self._json(404, {"ok": False, "error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path not in {"/listen", "/api/listen"}:
                self._json(404, {"ok": False, "error": "not found"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            body: dict[str, Any] = {}
            if length:
                try:
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                except json.JSONDecodeError:
                    self._json(400, {"ok": False, "error": "invalid json"})
                    return
            qs = parse_qs(parsed.query)
            track_id = str(body.get("track_id") or (qs.get("track_id") or [""])[0] or "").strip()
            audio = str(body.get("audio_path") or "").strip()
            path: Path | None = Path(audio) if audio else None
            if path is None or not path.is_file():
                if not track_id:
                    self._json(400, {"ok": False, "error": "track_id or audio_path required"})
                    return
                path = resolve_audio(track_id, results_dir)
            if path is None or not path.is_file():
                self._json(404, {"ok": False, "error": f"audio not found for track_id={track_id}", "track_id": track_id})
                return

            def _as_float(value: Any) -> float | None:
                if value is None or value == "":
                    return None
                try:
                    return float(value)
                except (TypeError, ValueError):
                    return None

            def _as_bool(value: Any) -> bool:
                if isinstance(value, bool):
                    return value
                return str(value or "").strip().lower() in {"1", "true", "yes", "y", "on"}

            swap = _as_bool(body.get("swap_channels"))
            gain = _as_float(body.get("gain"))
            start_s = _as_float(body.get("start_s"))
            end_s = _as_float(body.get("end_s"))
            focus = str(body.get("focus") or body.get("channel") or "both").strip() or "both"
            denoise = body.get("denoise", False)
            highpass_hz = _as_float(body.get("highpass_hz"))
            lowpass_hz = _as_float(body.get("lowpass_hz"))
            normalize = _as_bool(body.get("normalize"))
            preemph = _as_bool(body.get("preemph"))
            fix = _as_bool(body.get("fix"))
            try:
                result = engine.transcribe_file(
                    path,
                    swap_channels=swap,
                    gain=gain if gain is not None else 1.0,
                    start_s=start_s,
                    end_s=end_s,
                    focus=focus,
                    denoise=denoise,
                    highpass_hz=highpass_hz,
                    lowpass_hz=lowpass_hz,
                    normalize=normalize,
                    preemph=preemph,
                    fix=fix,
                )
            except Exception as exc:
                log.exception("transcribe failed")
                self._json(500, {"ok": False, "error": str(exc), "track_id": track_id})
                return
            result["track_id"] = track_id or path.parent.name
            result["audio_path"] = str(path)
            self._json(200 if result.get("ok") else 500, result)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    log.info("tone-listen on http://%s:%s results=%s", args.host, args.port, results_dir)
    try:
        server.serve_forever()
    finally:
        engine.close()


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
