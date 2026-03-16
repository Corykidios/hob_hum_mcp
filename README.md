# hob_hum_mcp

> *"Be very, very quiet, you're hunting rabbits."*

Unified audio MCP server — three capabilities in one:

| Domain | Tools | Backend |
|--------|-------|---------|
| **TTS** | `speak`, `generate_speech_file`, `list_voices` | Gemini 2.5 Flash TTS (80+ voices) |
| **STT** | `listen`, `transcribe_file`, `list_microphones` | faster-whisper (local, free) or OpenAI Whisper |
| **Music** | `play_notes`, `define_pattern`, `play_sequence`, `list_patterns` | Win32 MIDI + NumPy synthesis |

## Setup

```bash
cd C:\c\apps\servers\hob_hum_mcp
pip install fastmcp google-genai --break-system-packages
```

All other dependencies (sounddevice, numpy, webrtcvad-wheels, faster-whisper) are auto-installed on first use.

## Claude Desktop config

```json
"hob_hum": {
  "command": "python",
  "args": ["C:/c/apps/servers/hob_hum_mcp/server.py"],
  "env": {
    "GEMINI_API_KEY": "your-key-here"
  }
}
```

## Quick examples

**Speak something:**
`speak(text="Hello world", voice="Puck")`

**Listen to the user:**
`listen(timeout_seconds=30, local_model_size="small")`

**Play a C major chord:**
`play_notes(notes=[{"note":60},{"note":64},{"note":67}], tempo=120)`

**Define and loop a drum beat:**
```
define_pattern(name="kick", category="drums", notes=[
  {"synth_type":"kick","start_time":0.0,"duration":0.2},
  {"synth_type":"snare","start_time":0.5,"duration":0.15},
  {"synth_type":"kick","start_time":1.0,"duration":0.2},
  {"synth_type":"snare","start_time":1.5,"duration":0.15},
], pattern_bars=2.0)

play_sequence(patterns=[{"pattern_name":"kick","repeat_count":4}])
```
