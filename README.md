<div align="center">

# 🎬 → 📄 Video2TXT

**Drop a video. Get a polished, speaker-labeled, timestamped transcript.**

Self-hosted webinar & video transcription in a single Docker container —
OpenAI speech-to-text with **speaker diarization**, plus **LLM post-processing**
that fixes recognition errors and applies your domain glossary.

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Docker](https://img.shields.io/badge/Docker-single%20container-blue)](docker-compose.yml)
[![FastAPI](https://img.shields.io/badge/FastAPI-Python%203.12-009688)](app/main.py)
[![UI: Deutsch](https://img.shields.io/badge/UI-Deutsch-black)](app/static/index.html)

*Deutsche Version weiter unten · German version below ⬇️*

![Video2TXT — fertige Transkription mit „Transkribiert“-Stempel, laufender Pipeline und Transkript-Downloads](docs/screenshot.png)

</div>

---

## ✨ Features

- 🎯 **Speaker diarization** — `gpt-4o-transcribe-diarize` labels speakers (A/B/…) in every output format
- ⏱️ **Timestamped subtitles** — SRT, VTT and JSON (word-aligned segments) alongside plain text
- 🧠 **AI post-processing** — `gpt-5-mini` fixes ASR errors, applies your glossary (names, legal terms, product names), and structures paragraphs — without summarizing or dropping content
- 📝 **Custom glossary per job** — proper nouns and domain terms steer both recognition and correction (e.g. `pseudonymisiert`, `§ 266a StGB`, your brand names)
- 🖱️ **Polished web UI** — drag & drop, live pipeline progress, transcript preview with speaker chips, dark mode
- 📦 **One container, no database** — jobs live on disk; a single sequential worker keeps API costs predictable
- 💶 **Cheap** — roughly **€0.75 for a 2-hour webinar**

## 🚀 Quickstart

```bash
git clone https://github.com/PBaumfalk/video2txt.git
cd video2txt
cp env.example .env          # add your OPENAI_API_KEY
docker compose up -d --build
```

Open **http://localhost:8000**, drop in a video (`mp4`, `mov`, `mkv`, `webm`) or audio file (`m4a`, `mp3`, `wav`) — done.

> ⚠️ The UI ships **without authentication** by design. Run it on a trusted network, behind a VPN, or put a reverse proxy with auth in front.

## 🔄 How it works

```mermaid
flowchart LR
    A[🎬 Video upload] --> B[ffmpeg<br/>16 kHz mono,<br/>30-min chunks]
    B --> C[OpenAI<br/>gpt-4o-transcribe-diarize<br/>segments + speakers]
    C --> D[raw.txt · raw.srt<br/>raw.vtt · raw.json]
    D --> E[LLM post-processing<br/>gpt-5-mini + glossary]
    E --> F[✅ transkript_nachbearbeitet.txt]
```

1. **Extract & chunk** — ffmpeg pulls the audio track and cuts precise 30-minute chunks (stays well under the 25 MB API limit)
2. **Transcribe** — each chunk hits `/v1/audio/transcriptions`; timestamps are merged back with exact offsets
3. **Post-process** — the raw text is corrected chunk-wise (~15k chars with overlap context) against your glossary, then reassembled

## 📁 Outputs (per job)

| File | Contents |
|---|---|
| `transkript_nachbearbeitet.txt` | Corrected transcript with paragraphs and `[Sprecher X]` markers |
| `raw.txt` / `raw.srt` / `raw.vtt` | Raw transcript, subtitles with speaker prefixes on change |
| `raw.json` | Full segment data: `start`, `end`, `text`, `speaker` |

## ⚙️ Configuration (`.env`)

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | — | **Required** |
| `OPENAI_ASR_MODEL` | `gpt-4o-transcribe-diarize` | ASR model. Only models with timestamp support work; `whisper-1` is the fallback (the only one that accepts a glossary `prompt` during recognition) |
| `OPENAI_LLM_MODEL` | `gpt-5-mini` | Post-processing model |

> Note: speaker labels are assigned per 30-minute chunk, so "Speaker A" in chunk 2 may differ from chunk 1. For typical webinars (one main speaker) this is a non-issue.

## 🛠️ Tech stack

FastAPI · vanilla JS single-file UI (no build step) · ffmpeg · OpenAI API · Docker

Data lives in `./data/jobs/<id>/` (upload, intermediates, results) — mount it as a volume, clean up whenever you like.

---

## 🇩🇪 Deutsch

**Video2TXT** transkribiert Webinare und Videos in einem einzigen Docker-Container: Video per Drag & Drop hochladen, fertiges Transkript mit **Sprechererkennung**, **Zeitmarken** (SRT/VTT/JSON) und **KI-Nachbearbeitung** herunterladen.

Die Nachbearbeitung korrigiert Erkennungsfehler anhand deines Glossars (Eigennamen, Fachbegriffe), setzt Absätze und ändert dabei **nichts am Inhalt** — keine Kürzung, keine Zusammenfassung. Entstanden für juristische Webinare (DSGVO, StPO, Schriftsätze & Co.), nützlich für alles Gesprochene.

### Schnellstart

```bash
cp env.example .env          # OPENAI_API_KEY eintragen
docker compose up -d --build
# Oberfläche: http://localhost:8000
```

- **Kosten:** ca. 0,75 € pro 2-Stunden-Webinar
- **Ohne Login:** für internes Netz/VPN gedacht — bei öffentlichem Betrieb Reverse Proxy mit Auth davorsetzen
- **Glossar pro Auftrag** im Upload-Formular: korrekte Schreibweisen von Namen und Begriffen, wirkt auf Erkennung *und* Korrektur

## 📄 License

MIT © [Patrick Baumfalk](https://github.com/PBaumfalk) — siehe [LICENSE](LICENSE)
