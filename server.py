#!/usr/bin/env python3
"""
hob_hum_mcp — Unified Audio MCP Server
Combines:
  • TTS  — Gemini neural text-to-speech (speak, generate_speech_file, list_voices)
  • STT  — faster-whisper speech-to-text  (listen, transcribe_file, list_microphones)
  • Music— MIDI + synthesis playback      (play_notes, define_pattern, play_sequence, list_patterns)
"""

import os
import sys
import json
import time
import struct
import ctypes
import tempfile
import subprocess
import queue as _queue
from pathlib import Path

from fastmcp import FastMCP

mcp = FastMCP("hob_hum")


# ══════════════════════════════════════════════════════════════
# SHARED UTILITIES
# ══════════════════════════════════════════════════════════════

def _pip(*packages: str) -> None:
    """Silently install one or more pip packages."""
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--break-system-packages", "--quiet"] + list(packages),
        capture_output=True,
    )


def _wav_header(pcm_len: int, rate: int = 24000, channels: int = 1, bits: int = 16) -> bytes:
    """Build a 44-byte WAV header for raw PCM data."""
    h = bytearray(44)
    h[0:4]  = b"RIFF"
    struct.pack_into("<I", h,  4, 36 + pcm_len)
    h[8:12]  = b"WAVE"
    h[12:16] = b"fmt "
    struct.pack_into("<I", h, 16, 16)
    struct.pack_into("<H", h, 20, 1)                          # PCM
    struct.pack_into("<H", h, 22, channels)
    struct.pack_into("<I", h, 24, rate)
    struct.pack_into("<I", h, 28, rate * channels * bits // 8)
    struct.pack_into("<H", h, 32, channels * bits // 8)
    struct.pack_into("<H", h, 34, bits)
    h[36:40] = b"data"
    struct.pack_into("<I", h, 40, pcm_len)
    return bytes(h)


def _play_wav(path: str) -> None:
    """Play a WAV file on Windows using PowerShell SoundPlayer (blocking)."""
    subprocess.run(
        ["powershell", "-c", f"(New-Object Media.SoundPlayer '{path}').PlaySync()"],
        capture_output=True,
    )


# ══════════════════════════════════════════════════════════════
# TTS — GEMINI NEURAL TEXT-TO-SPEECH
# ══════════════════════════════════════════════════════════════

VOICES = [
    "Aoede", "Charon", "Fenrir", "Kore", "Leda", "Orus", "Puck", "Zephyr",
    "Achernar", "Acrux", "Algenib", "Algieba", "Alioth", "Alnilam", "Alrescha",
    "Alsephina", "Altair", "Aludra", "Ankaa", "Antlia", "Apus", "Arcturus",
    "Ateara", "Atlas", "Atrion", "Bellatrix", "Canopus", "Capella", "Castor",
    "Despina", "Diphda", "Electra", "Elnath", "Erinome", "Gacrux", "Gemma",
    "Hadar", "Hydrus", "Iapetus", "Io", "Izar", "Laomedeia", "Maia", "Megrez",
    "Mimosa", "Mintaka", "Mira", "Mirach", "Mirfak", "Mizar", "Musca", "Naos",
    "Nashira", "Nekkar", "Nereid", "Nihal", "Nix", "Phecda", "Pherkad",
    "Pollux", "Procyon", "Pulcherrima", "Rasalgethi", "Regulus", "Rigel",
    "Sadachbia", "Sadalbari", "Sadatoni", "Schedar", "Seginus", "Sirius",
    "Spica", "Sterope", "Sulafat", "Tarazed", "Tethys", "Thebe", "Umbriel",
    "Unukalhai", "Vega", "Vindemiatrix", "Wasat", "Zaniah", "Zubenelgenubi",
]


def _tts_generate(text: str, voice: str) -> bytes:
    """Call Gemini TTS and return raw 24 kHz 16-bit mono PCM bytes."""
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set")

    try:
        from google import genai
        from google.genai import types as gt
    except ImportError:
        _pip("google-genai")
        from google import genai
        from google.genai import types as gt

    import base64
    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(
        model="gemini-2.5-flash-preview-tts",
        contents=text,
        config=gt.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=gt.SpeechConfig(
                voice_config=gt.VoiceConfig(
                    prebuilt_voice_config=gt.PrebuiltVoiceConfig(voice_name=voice)
                )
            ),
        ),
    )
    raw = resp.candidates[0].content.parts[0].inline_data.data
    return base64.b64decode(raw)


@mcp.tool()
def speak(text: str, voice: str = "Aoede") -> str:
    """Speak text aloud through the computer speakers using Gemini neural TTS.

    Generates audio with Gemini and plays it immediately via Windows audio.
    Use list_voices to browse all 80+ available voices.

    Args:
        text: The text to speak aloud.
        voice: Gemini voice name (default: Aoede).
    """
    pcm = _tts_generate(text, voice)
    wav = _wav_header(len(pcm)) + pcm
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.write(wav)
    tmp.close()
    try:
        _play_wav(tmp.name)
        return f'Spoke aloud: "{text}" (voice: {voice})'
    finally:
        try:
            os.unlink(tmp.name)
        except Exception:
            pass


@mcp.tool()
def generate_speech_file(text: str, output_path: str, voice: str = "Aoede") -> str:
    """Generate speech from text and save it as a WAV file without playing it.

    Args:
        text: Text to convert to speech.
        output_path: Full file path for the output WAV (e.g. C:/audio/greeting.wav).
        voice: Gemini voice name (default: Aoede).
    """
    pcm = _tts_generate(text, voice)
    wav = _wav_header(len(pcm)) + pcm
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(wav)
    return f"Saved {len(wav):,} bytes to {output_path}"


@mcp.tool()
def list_voices() -> str:
    """List all available Gemini TTS voice names (80+ options)."""
    return "Available voices:\n" + ", ".join(VOICES)


# ══════════════════════════════════════════════════════════════
# STT — SPEECH-TO-TEXT (faster-whisper + VAD)
# ══════════════════════════════════════════════════════════════

def _ensure_audio() -> bool:
    """Make sure sounddevice and numpy are importable. Returns True if ready."""
    try:
        import sounddevice  # noqa: F401
        import numpy       # noqa: F401
        return True
    except ImportError:
        _pip("sounddevice", "numpy")
        try:
            import sounddevice  # noqa: F401
            import numpy       # noqa: F401
            return True
        except ImportError:
            return False


def _record_audio(
    timeout: int = 60,
    silence_secs: float = 2.0,
    initial_silence_secs: int = 30,
    device: str = "",
    vad_level: int = 2,
    sample_rate: int = 16000,
) -> bytes:
    """Record from mic until speech ends. Returns WAV bytes, or b'' on timeout."""
    import sounddevice as sd
    import numpy as np

    CHUNK_MS = 30
    CHUNK_N  = int(sample_rate * CHUNK_MS / 1000)
    sil_chunks = int(silence_secs * 1000 / CHUNK_MS)
    ini_chunks = int(initial_silence_secs * 1000 / CHUNK_MS) if initial_silence_secs > 0 else 0
    max_chunks = int(timeout * 1000 / CHUNK_MS) if timeout > 0 else 0

    # Best-effort WebRTC VAD, energy fallback
    vad = None
    try:
        import webrtcvad as _wv
        vad = _wv.Vad(vad_level)
    except ImportError:
        try:
            _pip("webrtcvad-wheels")
            import webrtcvad as _wv
            vad = _wv.Vad(vad_level)
        except Exception:
            pass

    def _is_speech(raw: bytes, arr) -> bool:
        if vad:
            try:
                return vad.is_speech(raw, sample_rate)
            except Exception:
                pass
        rms = float(np.sqrt(np.mean(arr.astype(np.float32) ** 2)))
        return rms > 300.0

    dev_idx = None
    if device:
        for i, d in enumerate(sd.query_devices()):
            if d["max_input_channels"] > 0 and (
                device.lower() in d["name"].lower() or str(i) == device
            ):
                dev_idx = i
                break

    q: "_queue.Queue[bytes]" = _queue.Queue()

    def _cb(indata, frames, t, status):  # noqa: ANN
        q.put(indata.copy())

    kw: dict = dict(
        samplerate=sample_rate, channels=1, dtype="int16",
        blocksize=CHUNK_N, callback=_cb,
    )
    if dev_idx is not None:
        kw["device"] = dev_idx

    chunks: list[bytes] = []
    started = False
    sil_streak = 0
    total = 0
    pre = 0

    with sd.InputStream(**kw):
        while True:
            try:
                chunk = q.get(timeout=1.0)
            except _queue.Empty:
                continue

            raw = chunk.tobytes()
            total += 1
            speaking = _is_speech(raw, chunk)

            if not started:
                if speaking:
                    started = True
                    chunks.append(raw)
                    sil_streak = 0
                else:
                    pre += 1
                    if ini_chunks > 0 and pre >= ini_chunks:
                        return b""
            else:
                chunks.append(raw)
                if speaking:
                    sil_streak = 0
                else:
                    sil_streak += 1
                    if sil_streak >= sil_chunks:
                        break

            if max_chunks > 0 and total >= max_chunks:
                break

    if not chunks:
        return b""
    raw_pcm = b"".join(chunks)
    return _wav_header(len(raw_pcm), rate=sample_rate) + raw_pcm


def _transcribe(wav_path: str, language: str, use_local: bool,
                model_size: str, oai_key: str) -> dict:
    """Transcribe an audio file. Returns a dict with transcript + metadata."""
    if not use_local:
        key = oai_key or os.environ.get("OPENAI_API_KEY", "")
        if not key:
            raise RuntimeError(
                "No OpenAI API key found. Either set OPENAI_API_KEY or use use_local_model=true."
            )
        try:
            import openai
        except ImportError:
            _pip("openai")
            import openai
        c = openai.OpenAI(api_key=key)
        with open(wav_path, "rb") as f:
            kw: dict = {"model": "whisper-1", "file": f}
            if language:
                kw["language"] = language
            r = c.audio.transcriptions.create(**kw)
        return {"transcript": r.text, "engine": "openai_whisper"}

    try:
        from faster_whisper import WhisperModel
    except ImportError:
        _pip("faster-whisper")
        from faster_whisper import WhisperModel

    try:
        model = WhisperModel(model_size, device="cuda", compute_type="float16")
    except Exception:
        model = WhisperModel(model_size, device="cpu", compute_type="int8")

    kw2: dict = {}
    if language:
        kw2["language"] = language
    segs, info = model.transcribe(wav_path, **kw2)
    text = " ".join(s.text.strip() for s in segs)
    return {
        "transcript": text,
        "engine": f"faster_whisper_{model_size}",
        "language_detected": info.language,
        "language_probability": round(info.language_probability, 3),
    }


@mcp.tool()
def listen(
    timeout_seconds: int = 60,
    silence_timeout_seconds: float = 2.0,
    initial_silence_timeout_seconds: int = 30,
    use_local_model: bool = True,
    local_model_size: str = "base",
    openai_api_key: str = "",
    language: str = "",
    input_device: str = "",
    vad_aggressiveness: int = 2,
    save_audio_to_file: str = "",
) -> str:
    """Record from microphone and transcribe speech to text using Whisper.

    Waits for the user to speak, captures until silence, then transcribes.
    Uses local faster-whisper by default — completely free, no API key needed.
    Dependencies (sounddevice, numpy, webrtcvad, faster-whisper) auto-install on first use.

    Args:
        timeout_seconds: Max total recording time in seconds. 0 means no limit.
        silence_timeout_seconds: Seconds of post-speech silence that ends the recording (default 2.0).
        initial_silence_timeout_seconds: Max seconds to wait for speech to start. 0 means no limit.
        use_local_model: True (default) = free local faster-whisper. False = OpenAI Whisper API.
        local_model_size: faster-whisper model — tiny (fastest), base, small, medium, large-v3 (best).
        openai_api_key: OpenAI key (only needed if use_local_model is false).
        language: ISO-639-1 language hint e.g. en, es, fr. Leave empty to auto-detect.
        input_device: Microphone device ID number or name fragment. Empty means system default.
        vad_aggressiveness: Voice activity detection sensitivity 0-3. Higher = more aggressive (default 2).
        save_audio_to_file: Optional path to save the recorded WAV for debugging.
    """
    if not _ensure_audio():
        return json.dumps({"status": "error", "message": "Could not install sounddevice/numpy"})

    wav = _record_audio(
        timeout=timeout_seconds,
        silence_secs=silence_timeout_seconds,
        initial_silence_secs=initial_silence_timeout_seconds,
        device=input_device,
        vad_level=vad_aggressiveness,
    )

    if not wav:
        return json.dumps({"status": "timeout", "message": "No speech detected within timeout period"})

    if save_audio_to_file:
        Path(save_audio_to_file).write_bytes(wav)

    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.write(wav)
    tmp.close()
    try:
        result = _transcribe(tmp.name, language, use_local_model, local_model_size, openai_api_key)
        result["status"] = "success"
        # Approximate duration: (bytes - 44 header) / (16000 Hz * 2 bytes)
        result["duration_seconds"] = round((len(wav) - 44) / 32000, 2)
        if save_audio_to_file:
            result["audio_saved_to"] = save_audio_to_file
        return json.dumps(result)
    except Exception as e:
        return json.dumps({"status": "error", "message": str(e)})
    finally:
        try:
            os.unlink(tmp.name)
        except Exception:
            pass


@mcp.tool()
def transcribe_file(
    audio_file_path: str,
    use_local_model: bool = True,
    local_model_size: str = "base",
    language: str = "",
    openai_api_key: str = "",
) -> str:
    """Transcribe an existing audio file (WAV, MP3, M4A, OGG, FLAC) to text.

    Args:
        audio_file_path: Full path to the audio file.
        use_local_model: True (default) = local faster-whisper (free). False = OpenAI Whisper API.
        local_model_size: Model size: tiny, base, small, medium, large-v3 (default: base).
        language: ISO-639-1 language hint e.g. en, fr. Empty = auto-detect.
        openai_api_key: OpenAI API key (only if use_local_model is false).
    """
    if not Path(audio_file_path).exists():
        return json.dumps({"status": "error", "message": f"File not found: {audio_file_path}"})
    try:
        result = _transcribe(audio_file_path, language, use_local_model, local_model_size, openai_api_key)
        result["status"] = "success"
        result["file"] = audio_file_path
        return json.dumps(result)
    except Exception as e:
        return json.dumps({"status": "error", "message": str(e)})


@mcp.tool()
def list_microphones() -> str:
    """List all available microphone input devices with their IDs and sample rates.

    Use the device ID number as the input_device argument when calling listen().
    The system default is marked with *.
    """
    if not _ensure_audio():
        return "Could not load sounddevice — it will auto-install on first call to listen()."
    import sounddevice as sd
    devs = sd.query_devices()
    default_in = sd.default.device[0]
    lines = ["Available microphones:"]
    for i, d in enumerate(devs):
        if d["max_input_channels"] > 0:
            star = " *" if i == default_in else ""
            lines.append(
                f"  [{i}] {d['name']}  "
                f"({d['max_input_channels']}ch, {int(d['default_samplerate'])}Hz){star}"
            )
    lines.append("\n(* = system default. Pass the [number] as input_device to listen())")
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════
# MUSIC — MIDI (WinMM) + WAVEFORM SYNTHESIS
# ══════════════════════════════════════════════════════════════

# ── Windows MIDI via winmm.dll (no extra packages) ──────────
try:
    _mm = ctypes.WinDLL("winmm")
    _mm.midiOutOpen.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_uint,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_ulong,
    ]
    _mm.midiOutOpen.restype  = ctypes.c_ulong
    _mm.midiOutShortMsg.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    _mm.midiOutShortMsg.restype  = ctypes.c_ulong
    _mm.midiOutClose.argtypes = [ctypes.c_void_p]
    _mm.midiOutClose.restype  = ctypes.c_ulong
    _MIDI_OK = True
except Exception:
    _MIDI_OK = False

_MIDI_MAPPER: int = ctypes.c_uint(-1).value   # 0xFFFFFFFF


def _midi_open():
    """Open default MIDI output (MIDI_MAPPER). Returns handle int or None."""
    if not _MIDI_OK:
        return None
    h = ctypes.c_void_p()
    if _mm.midiOutOpen(ctypes.byref(h), _MIDI_MAPPER, None, None, 0) == 0:
        return h.value
    return None


def _midi_send(handle: int, status: int, d1: int, d2: int) -> None:
    msg = (status & 0xFF) | ((d1 & 0xFF) << 8) | ((d2 & 0xFF) << 16)
    _mm.midiOutShortMsg(ctypes.c_void_p(handle), ctypes.c_ulong(msg))


def _midi_close(handle) -> None:
    if handle is not None:
        _mm.midiOutClose(ctypes.c_void_p(handle))


def _note_freq(note: int) -> float:
    """MIDI note → frequency in Hz."""
    return 440.0 * (2.0 ** ((note - 69) / 12.0))


def _synth_pcm(freq: float, duration: float, wave_type: str,
               amplitude: float, sr: int = 44100) -> bytes:
    """Generate 16-bit mono PCM bytes for a synthesized tone."""
    import numpy as np

    n = int(sr * duration)
    t = np.linspace(0, duration, n, endpoint=False)
    wt = wave_type.lower()

    if wt == "sine":
        w = np.sin(2 * np.pi * freq * t)
    elif wt == "square":
        w = np.sign(np.sin(2 * np.pi * freq * t))
    elif wt in ("saw", "sawtooth"):
        w = 2.0 * (t * freq - np.floor(t * freq + 0.5))
    elif wt == "triangle":
        w = 2.0 * np.abs(2.0 * (t * freq - np.floor(t * freq + 0.5))) - 1.0
    elif wt == "noise":
        w = np.random.uniform(-1.0, 1.0, n)
    elif wt == "kick":
        fsweep = np.linspace(160.0, 40.0, n)
        w = np.sin(2 * np.pi * np.cumsum(fsweep) / sr) * np.exp(-t * 18.0)
    elif wt == "snare":
        w = (0.7 * np.random.uniform(-1.0, 1.0, n)
             + 0.3 * np.sin(2 * np.pi * 200.0 * t)) * np.exp(-t * 22.0)
    elif wt in ("hihat", "hi_hat"):
        w = np.random.uniform(-1.0, 1.0, n) * np.exp(-t * 50.0)
    elif wt == "cymbal":
        w = np.random.uniform(-1.0, 1.0, n) * np.exp(-t * 6.0)
    elif wt in ("zap", "laser"):
        fsweep = np.linspace(freq * 2.0, freq * 0.3, n)
        w = np.sin(2 * np.pi * np.cumsum(fsweep) / sr) * np.exp(-t * 10.0)
    elif wt == "chime":
        harmonics = [1.0, 2.756, 5.404]
        w = sum(np.sin(2 * np.pi * freq * h * t) * np.exp(-t * 3.0 * h) for h in harmonics)
        w = w / len(harmonics)
    elif wt in ("pad", "drone"):
        w = (0.6 * np.sin(2 * np.pi * freq * t)
             + 0.4 * np.sin(2 * np.pi * freq * 1.005 * t))
        atk_n = min(int(0.3 * sr), n)
        if atk_n > 1:
            w[:atk_n] *= np.linspace(0.0, 1.0, atk_n)
    else:
        w = np.sin(2 * np.pi * freq * t)

    # Short attack/release envelope
    atk = min(int(0.01 * sr), n // 4)
    rel = min(int(0.05 * sr), n // 4)
    env = np.ones(n)
    if atk > 1:
        env[:atk] = np.linspace(0.0, 1.0, atk)
    if rel > 1:
        env[-rel:] = np.linspace(1.0, 0.0, rel)

    w = np.clip(w * env * amplitude, -1.0, 1.0)
    return (w * 32767.0).astype(np.int16).tobytes()


def _play_notes_core(notes: list, tempo: int = 120) -> str:
    """Core note-playback engine. Returns a human-readable status string."""
    midi_notes  = [n for n in notes if not n.get("synth_type")]
    synth_notes = [n for n in notes if n.get("synth_type")]
    parts: list[str] = []

    # ── MIDI playback ──────────────────────────────────────────
    if midi_notes:
        h = _midi_open()
        if h is not None:
            events: list[tuple] = []
            for n in midi_notes:
                st   = float(n.get("start_time", 0.0))
                dur  = float(n.get("duration", 0.5))
                note = int(n.get("note", 60))
                vel  = int(n.get("velocity", 80))
                ch   = int(n.get("channel", 0)) & 0x0F
                prog = int(n.get("instrument", 0))
                events.append((st,       "pc",  ch, prog, 0))
                events.append((st,       "on",  ch, note, vel))
                events.append((st + dur, "off", ch, note, 0))

            events.sort(key=lambda x: x[0])
            prog_cache: dict[int, int] = {}
            last_t = 0.0
            try:
                for t, kind, ch, p1, p2 in events:
                    gap = t - last_t
                    if gap > 0.0005:
                        time.sleep(gap)
                    last_t = t
                    if kind == "pc":
                        if prog_cache.get(ch) != p1:
                            _midi_send(h, 0xC0 | ch, p1, 0)
                            prog_cache[ch] = p1
                    elif kind == "on":
                        _midi_send(h, 0x90 | ch, p1, p2)
                    elif kind == "off":
                        _midi_send(h, 0x80 | ch, p1, 0)
            finally:
                _midi_close(h)
            parts.append(f"{len(midi_notes)} MIDI note(s)")
        else:
            parts.append("MIDI device unavailable (WinMM open failed)")

    # ── Synthesis playback ─────────────────────────────────────
    if synth_notes:
        if not _ensure_audio():
            parts.append("Synth skipped — sounddevice/numpy unavailable")
        else:
            try:
                import numpy as np
                import sounddevice as sd

                SR = 44100
                max_end = max(
                    float(n.get("start_time", 0.0)) + float(n.get("duration", 0.5))
                    for n in synth_notes
                )
                buf = np.zeros(int((max_end + 0.15) * SR), dtype=np.float32)

                for n in synth_notes:
                    start = float(n.get("start_time", 0.0))
                    dur   = float(n.get("duration", 0.5))
                    freq  = float(
                        n.get("synth_frequency") or _note_freq(int(n.get("note", 60)))
                    )
                    wtype = str(n.get("synth_type", "sine"))
                    amp   = float(n.get("synth_amplitude", 0.7))

                    pcm = _synth_pcm(freq, dur, wtype, amp, SR)
                    arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32767.0
                    s = int(start * SR)
                    e = s + len(arr)
                    if e > len(buf):
                        arr = arr[: len(buf) - s]
                        e = len(buf)
                    buf[s:e] += arr

                peak = float(np.max(np.abs(buf)))
                if peak > 1.0:
                    buf /= peak

                sd.play(buf, samplerate=SR, blocking=True)
                parts.append(f"{len(synth_notes)} synth note(s)")
            except Exception as ex:
                parts.append(f"Synth error: {ex}")

    return " + ".join(parts) if parts else "0 notes played"


# ── Pattern store ──────────────────────────────────────────────
_PATTERNS: dict = {}


@mcp.tool()
def play_notes(notes: list, tempo: int = 120) -> str:
    """Play musical notes using MIDI (128 GM instruments) or waveform synthesis.

    Each note in the list is an object. Fields:
      note            MIDI pitch 0-127. 60=middle C, 69=A4. Default 60.
      velocity        Attack strength 0-127. 40=soft, 80=normal, 110=loud. Default 80.
      start_time      Start offset in seconds. 0=simultaneous, 0.5=half second in. Default 0.
      duration        Length in seconds. 0.25=16th, 0.5=8th, 1.0=quarter. Default 0.5.
      channel         MIDI channel 0-15. Default 0.
      instrument      GM program 0-127. 0=Piano, 25=Guitar, 40=Violin, 56=Trumpet, 73=Flute.
      synth_type      Triggers synthesis instead of MIDI. Options: sine, square, sawtooth,
                      triangle, noise, kick, snare, hihat, cymbal, zap, chime, pad, drone.
      synth_frequency Frequency in Hz (overrides note pitch when using synth). e.g. 440.
      synth_amplitude Volume 0.0-1.0 for synth notes. Default 0.7.

    Args:
        notes: List of note objects. See field descriptions above.
        tempo: BPM reference (informational — timing uses start_time in seconds). Default 120.

    Examples:
        Middle C for 1 second    : [{"note": 60, "duration": 1.0}]
        C major chord             : [{"note":60},{"note":64},{"note":67}]
        Kick then snare           : [{"synth_type":"kick","duration":0.2},{"synth_type":"snare","start_time":0.5,"duration":0.1}]
        Violin melody             : [{"note":64,"instrument":40,"duration":0.5},{"note":67,"instrument":40,"start_time":0.5,"duration":0.5}]
    """
    try:
        return _play_notes_core(notes, tempo)
    except Exception as e:
        return f"Error playing notes: {e}"


@mcp.tool()
def define_pattern(
    name: str,
    notes: list,
    tempo: int = 120,
    description: str = "",
    category: str = "uncategorized",
    tags: list = [],
    pattern_bars: float = 4.0,
) -> str:
    """Define a reusable musical pattern for playback with play_sequence.

    Patterns are stored in memory for the session. Create drum loops, melodies,
    bass lines, chord progressions — anything you want to repeat or combine.

    Args:
        name: Unique pattern identifier (e.g. 'house_kick', 'verse_melody', 'bass_line').
        notes: List of note objects (same format as play_notes).
        tempo: Default tempo in BPM for this pattern. Default 120.
        description: Optional description of what the pattern sounds like.
        category: Organizational category e.g. drums, bass, melody, chords. Default uncategorized.
        tags: List of tag strings e.g. ['loop', 'funk', '4bar'].
        pattern_bars: Logical pattern length in bars — sets repeat spacing in play_sequence. Default 4.0.
    """
    if not notes:
        return "Error: notes list cannot be empty"

    duration = max(
        float(n.get("start_time", 0.0)) + float(n.get("duration", 0.5)) for n in notes
    )
    _PATTERNS[name] = {
        "name": name, "notes": notes, "tempo": tempo,
        "description": description, "category": category,
        "tags": list(tags), "pattern_bars": pattern_bars, "duration": duration,
    }
    label = f"[{category}] " if category and category != "uncategorized" else ""
    desc  = f" — {description}" if description else ""
    return f"Pattern '{name}' defined: {len(notes)} notes, {duration:.2f}s, {tempo} BPM  {label}{desc}".strip()


@mcp.tool()
def play_sequence(
    patterns: list = [],
    notes: list = [],
    tempo: int = 120,
) -> str:
    """Play a composition from defined patterns and/or individual notes.

    Pattern reference objects support these transformation fields:
      pattern_name        Name of the pattern to play (required).
      start_time_offset   When to start this pattern in seconds (default 0).
      repeat_count        Times to repeat the pattern — each repeat follows the previous (default 1).
      transpose           Semitones to shift all MIDI notes, -12 to +12 (default 0).
      velocity_scale      Multiply all velocities, 0.1-2.0 (default 1.0).
      duration_scale      Multiply all note durations, 0.1-4.0 (default 1.0).
      instrument_override Override GM instrument for every note in the pattern.

    Args:
        patterns: List of pattern reference objects. Use list_patterns to see defined names.
        notes: Additional individual notes to mix in alongside patterns.
        tempo: Global tempo in BPM. Default 120.

    Example:
        4 bars of drums then melody on top:
        patterns=[{"pattern_name":"drums","repeat_count":4},{"pattern_name":"melody","start_time_offset":8.0}]
    """
    if not patterns and not notes:
        return "Error: provide at least one pattern reference or individual note"

    all_notes: list = list(notes)

    for ref in patterns:
        pname = str(ref.get("pattern_name", ""))
        if pname not in _PATTERNS:
            return (
                f"Error: pattern '{pname}' not found. "
                f"Available: {', '.join(_PATTERNS) or 'none — use define_pattern first'}"
            )
        p       = _PATTERNS[pname]
        offset  = float(ref.get("start_time_offset", 0.0))
        repeats = int(ref.get("repeat_count", 1))
        trans   = int(ref.get("transpose", 0))
        vscale  = float(ref.get("velocity_scale", 1.0))
        dscale  = float(ref.get("duration_scale", 1.0))
        iover   = ref.get("instrument_override")

        for rep in range(repeats):
            rep_off = offset + rep * p["duration"]
            for n in p["notes"]:
                note = dict(n)
                note["start_time"] = float(n.get("start_time", 0.0)) + rep_off
                note["duration"]   = float(n.get("duration", 0.5)) * dscale
                if "note" in note:
                    note["note"]     = max(0, min(127, note["note"] + trans))
                if "velocity" in note:
                    note["velocity"] = max(0, min(127, int(note["velocity"] * vscale)))
                if iover is not None:
                    note["instrument"] = iover
                all_notes.append(note)

    return _play_notes_core(all_notes, tempo)


@mcp.tool()
def list_patterns() -> str:
    """List all defined musical patterns — names, categories, durations, and descriptions."""
    if not _PATTERNS:
        return "No patterns defined yet. Use define_pattern to create reusable musical patterns."

    by_cat: dict = {}
    for p in _PATTERNS.values():
        by_cat.setdefault(p["category"], []).append(p)

    lines = [f"Defined patterns ({len(_PATTERNS)} total):"]
    for cat in sorted(by_cat):
        lines.append(f"\n  [{cat}]")
        for p in by_cat[cat]:
            tags = f"  #{' #'.join(p['tags'])}" if p.get("tags") else ""
            desc = f" — {p['description']}" if p.get("description") else ""
            lines.append(
                f"    '{p['name']}': {len(p['notes'])} notes, "
                f"{p['duration']:.2f}s, {p['tempo']} bpm{desc}{tags}"
            )
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    mcp.run()
