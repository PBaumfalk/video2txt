"""LLM-Nachbearbeitung des Roh-Transkripts (Fehlerkorrektur, Fachbegriffe, Absätze)."""

from __future__ import annotations

import os

from openai import AsyncOpenAI

LLM_MODEL = os.getenv("OPENAI_LLM_MODEL", "gpt-5-mini")
CHUNK_CHARS = 15_000
CONTEXT_CHARS = 500  # Vorlauf-Kontext aus dem vorherigen Abschnitt

SYSTEM_PROMPT = """Du bearbeitest ein automatisch erstelltes deutsches Transkript (Spracherkennung) nach.

STRENGE REGELN:
- Inhalt 1:1 übertragen. NICHT kürzen, NICHT zusammenfassen, NICHTS weglassen, NICHTS hinzuerfinden.
- Offensichtliche Erkennungsfehler still korrigieren (aus dem Kontext erschließbar).
- Rechtschreibung, Grammatik und Zeichensetzung glattziehen; Füllwörter ("ähm") und doppelte Wörter ("der der") entfernen. Sonst Wortlaut und gesprochene Sprache bewahren (kein Umschreiben in Schriftsprache).
- Sinnvolle Absätze (Leerzeilen) bei Themen- oder Sprecherwechsel einfügen.
- Der Rohtext kann Marken wie [Sprecher A] / [Sprecher B] enthalten (automatische Sprechererkennung). Diese Marken beibehalten und an Absatzanfänge setzen; keine neuen erfinden, keine Sprecher-Namen raten. Marken an Chunk-Grenzen, die mitten im Redefluss stehen, dürfen entfallen.
- Eigennamen, die nicht sicher bekannt sind, nicht raten; nur korrigieren, wenn die richtige Form eindeutig ist.
- Gib ausschließlich den nachbearbeiteten Text zurück, ohne Kommentar, ohne Markdown-Überschriften.

KORREKTURREFERENZ (korrekte Schreibweisen von Namen und Fachbegriffen in diesem Material):
{glossary}"""

DEFAULT_GLOSSARY = (
    "Patrick Baumfalk, Kanzlei Baumfalk (Kerpen/Witten), pseudonymisiert, DSGVO, "
    "StPO, StGB, BGHSt, Anhörungsrüge, Strafprozess, Schriftsatz, Freispruch, "
    "Verbotsirrtum, Claude Code, ChatGPT, Perplexity, RA-MICRO, beck-online, "
    "beck-aktuell, Noxtua, Deubner Verlag, Stirling PDF, NotebookLM"
)


def _split_chunks(text: str) -> list[str]:
    """Teilt an Absatz-/Zeilengrenzen in Stücke bis CHUNK_CHARS."""
    lines = text.split("\n")
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for line in lines:
        if current_len + len(line) > CHUNK_CHARS and current:
            chunks.append("\n".join(current))
            current = []
            current_len = 0
        current.append(line)
        current_len += len(line) + 1
    if current:
        chunks.append("\n".join(current))
    return chunks


async def postprocess(raw_text: str, glossary: str = "") -> str:
    """Korrigiert das Roh-Transkript chunkweise per LLM und fügt es wieder zusammen."""
    client = AsyncOpenAI()
    system = SYSTEM_PROMPT.format(glossary=glossary.strip() or DEFAULT_GLOSSARY)
    chunks = _split_chunks(raw_text)
    output_parts: list[str] = []

    for i, chunk in enumerate(chunks):
        context_hint = ""
        if i > 0:
            # letzte Zeichen des vorherigen Abschnitts als Kontext (nicht wiederholen)
            context_hint = (
                "Kontext — das Ende des vorherigen Abschnitts (NICHT wiederholen, "
                "nur zur Orientierung):\n"
                f"\"\"\"{output_parts[-1][-CONTEXT_CHARS:]}\"\"\"\n\n"
            )
        resp = await client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": (
                        f"{context_hint}Bearbeite jetzt diesen Abschnitt "
                        f"(Teil {i + 1} von {len(chunks)}) nach:\n\n{chunk}"
                    ),
                },
            ],
        )
        output_parts.append(resp.choices[0].message.content.strip())

    return "\n\n".join(output_parts) + "\n"
