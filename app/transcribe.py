"""Audio-Extraktion, Chunking und OpenAI-Transkription mit Zeitstempel-Merge."""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from openai import AsyncOpenAI

ASR_MODEL = os.getenv("OPENAI_ASR_MODEL", "gpt-4o-transcribe-diarize")
CHUNK_SECONDS = 900  # 15 Min -> ~4 MB, robustere Requests + feinerer Fortschritt
REQUEST_TIMEOUT = 480  # Sekunden; hängende API-Requests werden abgebrochen und wiederholt
MAX_RETRIES = 3


@dataclass
class Segment:
    start: float
    end: float
    text: str
    speaker: str | None = None  # nur bei diarize-Modellen befüllt ("A", "B", …)


@dataclass
class TranscriptionResult:
    segments: list[Segment] = field(default_factory=list)

    @property
    def text(self) -> str:
        """Rohtext; bei vorhandenen Sprecher-Labels Absatz + [Sprecher X] pro Wechsel."""
        if not any(s.speaker for s in self.segments):
            return "\n".join(s.text.strip() for s in self.segments if s.text.strip())
        parts: list[str] = []
        last_speaker: str | None = None
        for s in self.segments:
            if not s.text.strip():
                continue
            if s.speaker and s.speaker != last_speaker:
                parts.append(f"\n[Sprecher {s.speaker}]")
                last_speaker = s.speaker
            parts.append(s.text.strip())
        return " ".join(parts).strip()


async def _run(cmd: list[str]) -> None:
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    _, stderr = await proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg fehlgeschlagen ({cmd[0]}): {stderr.decode()[-500:]}")


async def probe_duration(path: Path) -> float:
    proc = await asyncio.create_subprocess_exec(
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path),
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe fehlgeschlagen: {stderr.decode()[-500:]}")
    return float(stdout.decode().strip())


async def extract_and_split(video: Path, workdir: Path) -> tuple[list[Path], list[float]]:
    """Extrahiert 16-kHz-Mono-Opus und schneidet präzise 30-Min-Chunks (-ss/-t).

    Gibt Chunk-Pfade und deren exakte Zeit-Offsets zurück.
    """
    duration = await probe_duration(video)
    chunks: list[Path] = []
    offsets: list[float] = []
    offset = 0.0
    while offset < duration:
        chunk = workdir / f"chunk_{len(chunks):03d}.webm"  # Opus in WebM (opus-Container wird von der API abgelehnt)
        await _run([
            "ffmpeg", "-y", "-ss", str(offset), "-t", str(CHUNK_SECONDS),
            "-i", str(video), "-vn", "-ac", "1", "-ar", "16000",
            "-c:a", "libopus", "-b:a", "32k", str(chunk),
        ])
        chunks.append(chunk)
        offsets.append(offset)
        offset += CHUNK_SECONDS
    return chunks, offsets


async def _transcribe_chunk(client: AsyncOpenAI, chunk: Path, glossary: str) -> list[Segment]:
    # Zeitmarken bekommt man nur von whisper-1 (verbose_json) oder
    # gpt-4o-transcribe-diarize (diarized_json); gpt-4o-transcribe liefert nur Text.
    if "diarize" in ASR_MODEL:
        kwargs: dict = {
            "model": ASR_MODEL,
            "response_format": "diarized_json",
            "chunking_strategy": "auto",
            # diarize-Modell unterstützt keinen prompt-Parameter
        }
        mode = "diarized"
    elif ASR_MODEL.startswith("whisper"):
        kwargs = {
            "model": ASR_MODEL,
            "response_format": "verbose_json",
            "timestamp_granularities": ["segment"],
            "prompt": glossary or None,
        }
        mode = "verbose"
    else:
        raise RuntimeError(
            f"Modell {ASR_MODEL} liefert keine Zeitmarken — "
            "OPENAI_ASR_MODEL auf whisper-1 oder gpt-4o-transcribe-diarize setzen"
        )
    kwargs["language"] = "de"

    last_error: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            with chunk.open("rb") as fh:
                resp = await asyncio.wait_for(
                    client.audio.transcriptions.create(file=fh, **kwargs),
                    timeout=REQUEST_TIMEOUT,
                )
            return [
                Segment(
                    start=float(s.start),
                    end=float(s.end),
                    text=s.text,
                    speaker=getattr(s, "speaker", None),
                )
                for s in (getattr(resp, "segments", None) or [])
            ]
        except Exception as exc:  # API- und Netzwerkfehler
            last_error = exc
            await asyncio.sleep(2 ** attempt * 5)
    raise RuntimeError(f"Chunk {chunk.name} nach {MAX_RETRIES} Versuchen fehlgeschlagen: {last_error}")


async def transcribe(
    video: Path,
    workdir: Path,
    glossary: str,
    on_progress=None,
) -> TranscriptionResult:
    """Komplette ASR-Pipeline: extrahieren, chunkweise transkribieren, mergen."""
    client = AsyncOpenAI()
    chunks, offsets = await extract_and_split(video, workdir)
    result = TranscriptionResult()
    for i, (chunk, chunk_offset) in enumerate(zip(chunks, offsets)):
        if on_progress:
            on_progress(i, len(chunks))
        segments = await _transcribe_chunk(client, chunk, glossary)
        for s in segments:
            result.segments.append(
                Segment(s.start + chunk_offset, s.end + chunk_offset, s.text, s.speaker)
            )
        chunk.unlink()
    return result


def _fmt_srt_ts(seconds: float) -> str:
    ms = round(seconds * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _fmt_vtt_ts(seconds: float) -> str:
    return _fmt_srt_ts(seconds).replace(",", ".")


def _speaker_prefixes(segments: list[Segment]) -> list[str]:
    """'Sprecher A: ' nur am Segment, in dem der Sprecher wechselt (Untertitel-Konvention)."""
    prefixes: list[str] = []
    last: str | None = None
    for s in segments:
        prefix = ""
        if s.speaker and s.speaker != last:
            prefix = f"Sprecher {s.speaker}: "
        prefixes.append(prefix)
        last = s.speaker or last
    return prefixes


def write_outputs(result: TranscriptionResult, outdir: Path, stem: str = "raw") -> list[str]:
    """Schreibt raw.txt, raw.srt, raw.vtt, raw.json. Gibt Dateinamen zurück."""
    written = []
    prefixes = _speaker_prefixes(result.segments)

    txt = outdir / f"{stem}.txt"
    txt.write_text(result.text + "\n", encoding="utf-8")
    written.append(txt.name)

    srt_lines = []
    for i, (s, prefix) in enumerate(zip(result.segments, prefixes), 1):
        srt_lines.append(f"{i}\n{_fmt_srt_ts(s.start)} --> {_fmt_srt_ts(s.end)}\n{prefix}{s.text.strip()}\n")
    srt = outdir / f"{stem}.srt"
    srt.write_text("\n".join(srt_lines), encoding="utf-8")
    written.append(srt.name)

    vtt_lines = ["WEBVTT\n"]
    for s, prefix in zip(result.segments, prefixes):
        vtt_lines.append(f"{_fmt_vtt_ts(s.start)} --> {_fmt_vtt_ts(s.end)}\n{prefix}{s.text.strip()}\n")
    vtt = outdir / f"{stem}.vtt"
    vtt.write_text("\n".join(vtt_lines), encoding="utf-8")
    written.append(vtt.name)

    js = outdir / f"{stem}.json"
    js.write_text(
        json.dumps(
            {
                "model": ASR_MODEL,
                "text": result.text,
                "segments": [
                    {
                        "start": round(s.start, 3),
                        "end": round(s.end, 3),
                        "text": s.text,
                        **({"speaker": s.speaker} if s.speaker else {}),
                    }
                    for s in result.segments
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    written.append(js.name)
    return written
