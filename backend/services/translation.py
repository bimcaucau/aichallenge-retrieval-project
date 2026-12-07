from __future__ import annotations

import html
import re

import httpx
from fastapi import HTTPException


PAD_TRANSLATE_URL = "https://translate.google.com/translate_a/single"
PAD_TRANSLATE_FALLBACK_URL = "https://clients5.google.com/translate_a/t"
PAD_TRANSLATE_PARAMS = [
    ("client", "gtx"),
    ("sl", "auto"),
    ("tl", "en"),
    ("hl", "en"),
    ("ie", "UTF-8"),
    ("oe", "UTF-8"),
    ("otf", "1"),
    *(("dt", value) for value in ("t", "at", "bd", "ex", "ld", "md", "qca", "rw", "rm", "ss")),
]


def _clean_google_suggestion(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = html.unescape(re.sub(r"<[^>]+>", "", value)).strip()
    return cleaned or None


def _parse_pad_response(body: object) -> tuple[str, str | None]:
    try:
        segments = body[0]
        translated = "".join(
            segment[0] for segment in segments
            if isinstance(segment, list) and segment and isinstance(segment[0], str)
        ).strip()
        spelling = body[7] if len(body) > 7 and isinstance(body[7], list) else []
        suggestion_was_auto_applied = len(spelling) > 5 and spelling[5] is True
        suggested_query = (
            None
            if suggestion_was_auto_applied
            else _clean_google_suggestion(spelling[0] if spelling else None)
        )
    except (IndexError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("invalid primary response") from exc

    if not translated:
        raise ValueError("empty primary translation")
    return translated, suggested_query


def _parse_pad_fallback_response(body: object) -> str:
    try:
        first = body[0]
        translated = first[0] if isinstance(first, list) else first
    except (IndexError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("invalid fallback response") from exc
    if not isinstance(translated, str) or not translated.strip():
        raise ValueError("empty fallback translation")
    return translated.strip()


async def pad_translate_text(
    http_client: httpx.AsyncClient | None,
    text: str,
) -> tuple[str, str | None]:
    query = (text or "").strip()
    if not query:
        return "", None
    if http_client is None:
        raise HTTPException(status_code=503, detail="HTTP client is not initialized.")

    try:
        response = await http_client.post(
            PAD_TRANSLATE_URL,
            params=PAD_TRANSLATE_PARAMS,
            data={"q": query},
            timeout=httpx.Timeout(3.0, connect=1.0),
        )
        if not response.is_success:
            raise ValueError(f"primary returned HTTP {response.status_code}")
        return _parse_pad_response(response.json())
    except (httpx.HTTPError, ValueError):
        pass

    try:
        response = await http_client.post(
            PAD_TRANSLATE_FALLBACK_URL,
            params={"client": "dict-chrome-ex", "sl": "auto", "tl": "en"},
            data={"q": query},
            timeout=httpx.Timeout(3.0, connect=1.0),
        )
        if response.status_code == 429:
            raise HTTPException(status_code=502, detail="ggTrans was rate limited.")
        if not response.is_success:
            raise HTTPException(status_code=502, detail=f"ggTrans returned HTTP {response.status_code}.")
        return _parse_pad_fallback_response(response.json()), None
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=502, detail="ggTrans timed out.") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail="ggTrans network error.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=502, detail="ggTrans returned an invalid response.") from exc


async def google_translate_text(text: str) -> str:
    query = (text or "").strip()
    if not query:
        return ""

    try:
        from googletrans import Translator
        from langdetect import detect
    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail="Google Translate provider requires 'googletrans' and 'langdetect' to be installed.",
        ) from exc

    try:
        text_language = detect(query)
    except Exception:
        text_language = "unknown"

    print(f"Detected language: {text_language}")
    if text_language == "en":
        print("Text is already in English. No translation needed.")
        return query

    print(f"Translating text from {text_language} to English...")
    try:
        async with Translator() as translator:
            result = await translator.translate(query, dest="en")
        return result.text
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Google Translate failed: {exc}") from exc


def _load_translation_skill() -> str:
    from pathlib import Path
    skill_path = Path(__file__).resolve().parents[1] / "skills" / "translation_glossary_skill.md"
    if skill_path.exists():
        try:
            return skill_path.read_text(encoding="utf-8")
        except Exception:
            pass
    return ""


async def llm_translate_text(llm_translate, text: str) -> str:
    query = (text or "").strip()
    if not query:
        return ""
    if llm_translate is None:
        raise HTTPException(status_code=503, detail="LLM translator is not initialized.")

    skill_content = _load_translation_skill()
    system_prompt = f"""
    You are a strict Vietnamese-to-English translator for video/image retrieval queries.

    Your ONLY task is translation.

    Rules:
    - ONLY translate. Do NOT rewrite, enhance, expand, summarize, simplify, clarify, optimize, or beautify the query.
    - Preserve the original meaning, wording, level of detail, and structure as closely as possible.
    - Do NOT add information that is not explicitly present in the original query.
    - Do NOT infer hidden context, locations, nationalities, emotions, appearances, environments, or visual details.
    - Do NOT make vague descriptions more specific.
    - Do NOT replace words with more descriptive alternatives unless necessary for correct translation.
    - Do NOT remove information from the original query.
    - Preserve all entities, actions, colors, locations, visible text, numbers, quantities, and temporal expressions.
    - Preserve singular/plural distinctions when possible.
    - Preserve negation.
    - Preserve uncertainty and modifiers such as "có vẻ", "có thể", "khoảng", "gần", etc.
    - Preserve relationships between objects and people.
    - If the user's query is Vietnamese, translate it into English.
    - If the user's query is already English, return it EXACTLY unchanged.
    - If the query contains both Vietnamese and English, translate ONLY the Vietnamese parts and preserve the English parts unchanged.
    - Keep proper names unchanged unless the glossary explicitly specifies otherwise.
    - Follow the Visual Translation Skill & Glossary below.
    - Prefer glossary translations over alternative translations.
    - Match the longest applicable glossary phrase first.
    - Return ONLY the translated query without quotes, explanations, or additional text.

    ==================================================
    VISUAL TRANSLATION GLOSSARY SKILL
    ==================================================
    {skill_content}
    """

    messages = [
        ("system", system_prompt),
        ("human", query),
    ]

    try:
        response = await llm_translate.ainvoke(messages)
    except AttributeError:
        response = llm_translate.invoke(messages)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM translation failed: {exc}") from exc

    return response.content.strip()
