"""Hybrid LLM client supporting streaming and sync generation across Ollama, OpenAI, Gemini, and offline synthesis."""

from __future__ import annotations

import json
import logging
import re
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Iterator, List, Optional

from app.config import Settings
from app.mcp_retriever import FACET_LABELS, MCPContextBundle

logger = logging.getLogger(__name__)


def _post_json(
    url: str,
    payload: Dict[str, Any],
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 15.0,
) -> Dict[str, Any]:
    """Perform a minimal JSON HTTP POST using standard library urllib."""
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=req_headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return json.loads(resp.read().decode("utf-8"))


def _open_stream(
    url: str,
    payload: Dict[str, Any],
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 30.0,
):
    """Open a streaming HTTP POST response using standard library urllib."""
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=req_headers, method="POST")
    return urllib.request.urlopen(req, timeout=timeout)  # noqa: S310


def _extract_relevant_lines(query: str, text: str, max_lines: int = 8) -> List[str]:
    """Select the most relevant section window from a chunk so multi-step instructions stay intact."""
    query_terms = set(re.findall(r"[a-z0-9]+", query.lower()))
    lines = [line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("# ")]
    if not lines:
        return []

    best_idx = 0
    best_score = -1
    for idx, line in enumerate(lines):
        line_terms = set(re.findall(r"[a-z0-9]+", line.lower()))
        overlap = len(query_terms & line_terms)
        if overlap > best_score:
            best_score = overlap
            best_idx = idx

    start = max(0, best_idx - 1) if best_score > 0 else 0
    end = min(len(lines), start + max_lines)
    return lines[start:end]


class HybridLLMClient:
    """Routes sync and streaming generation to Ollama, OpenAI, Gemini, or offline extractive synthesis."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.last_error: Optional[str] = None

    def generate(self, bundle: MCPContextBundle) -> Dict[str, str]:
        """Return {'answer': ..., 'provider': ...} for the given MCP context bundle."""
        tokens: List[str] = []
        provider = "extractive_offline"
        for event in self.stream_generate(bundle):
            if "token" in event:
                tokens.append(event["token"])
            if event.get("done"):
                provider = str(event.get("provider", provider))
        return {"answer": "".join(tokens).strip(), "provider": provider}

    def stream_generate(self, bundle: MCPContextBundle) -> Iterator[Dict[str, Any]]:
        """Yield incremental {'token': str} events followed by {'done': True, 'provider': str}."""
        fallback_msg = (
            "I could not find relevant details for that question in the current knowledge base "
            "(Product Manual, Troubleshooting Guide, or Warranty Information). "
            "Could you share your device model, error code, or upload a relevant document?"
        )

        for provider in self._resolve_provider_order():
            emitted_any = False
            try:
                if provider == "ollama":
                    for tok in self._stream_ollama(bundle.prompt):
                        emitted_any = True
                        yield {"token": tok}
                    yield {"done": True, "provider": f"ollama:{self.settings.ollama_model}"}
                    return

                if provider == "openai" and self.settings.openai_api_key:
                    for tok in self._stream_openai(bundle.prompt):
                        emitted_any = True
                        yield {"token": tok}
                    yield {"done": True, "provider": f"openai:{self.settings.openai_model}"}
                    return

                if provider == "gemini" and self.settings.gemini_api_key:
                    used_model = self.settings.gemini_model
                    for event in self._stream_gemini(bundle.prompt):
                        if "model" in event:
                            used_model = event["model"]
                        if "token" in event:
                            emitted_any = True
                            yield {"token": event["token"]}
                    self.last_error = None
                    yield {"done": True, "provider": f"gemini:{used_model}"}
                    return

                if provider == "extractive":
                    if not bundle.has_relevant_results:
                        yield {"token": fallback_msg}
                        yield {"done": True, "provider": "fallback_no_results"}
                        return
                    answer = self._extractive_synthesize(bundle)
                    for chunk in re.findall(r"\S+\s*", answer):
                        yield {"token": chunk}
                        time.sleep(0.008)
                    yield {"done": True, "provider": "extractive_offline"}
                    return
            except Exception as exc:  # noqa: BLE001
                logger.warning("LLM provider '%s' stream failed (%s); falling back.", provider, exc)
                if emitted_any:
                    yield {"done": True, "provider": f"{provider}:partial"}
                    return

        if not bundle.has_relevant_results:
            yield {"token": fallback_msg}
            yield {"done": True, "provider": "fallback_no_results"}
            return

        answer = self._extractive_synthesize(bundle)
        yield {"token": answer}
        yield {"done": True, "provider": "extractive_offline"}

    def _resolve_provider_order(self) -> List[str]:
        pref = self.settings.llm_provider.lower()
        if pref == "extractive":
            return ["extractive"]
        if pref in {"ollama", "openai", "gemini"}:
            return [pref, "extractive"]
        order: List[str] = []
        if self.settings.openai_api_key:
            order.append("openai")
        if self.settings.gemini_api_key:
            order.append("gemini")
        order.extend(["ollama", "extractive"])
        return order

    def _stream_ollama(self, prompt: str) -> Iterator[str]:
        url = f"{self.settings.ollama_base_url.rstrip('/')}/api/generate"
        with _open_stream(
            url,
            {"model": self.settings.ollama_model, "prompt": prompt, "stream": True},
            timeout=30.0,
        ) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8").strip()
                if not line:
                    continue
                obj = json.loads(line)
                token = obj.get("response", "")
                if token:
                    yield token
                if obj.get("done"):
                    break

    def _stream_openai(self, prompt: str) -> Iterator[str]:
        with _open_stream(
            "https://api.openai.com/v1/chat/completions",
            {
                "model": self.settings.openai_model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
                "stream": True,
            },
            headers={"Authorization": f"Bearer {self.settings.openai_api_key}"},
            timeout=30.0,
        ) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8").strip()
                if not line.startswith("data: "):
                    continue
                payload = line[6:]
                if payload == "[DONE]":
                    break
                obj = json.loads(payload)
                delta = obj["choices"][0].get("delta", {})
                token = delta.get("content", "")
                if token:
                    yield token

    def _stream_gemini(self, prompt: str) -> Iterator[Dict[str, str]]:
        candidates = []
        for m in [self.settings.gemini_model, "gemini-flash-lite-latest", "gemini-3-flash-preview"]:
            if m and m not in candidates:
                candidates.append(m)

        last_exc: Optional[Exception] = None
        for model in candidates:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model}:streamGenerateContent?alt=sse&key={self.settings.gemini_api_key}"
            )
            emitted = False
            try:
                with _open_stream(
                    url,
                    {"contents": [{"parts": [{"text": prompt}]}]},
                    timeout=12.0,
                ) as resp:
                    for raw_line in resp:
                        line = raw_line.decode("utf-8").strip()
                        if not line.startswith("data: "):
                            continue
                        obj = json.loads(line[6:])
                        cands = obj.get("candidates") or []
                        if not cands:
                            continue
                        parts = cands[0].get("content", {}).get("parts") or []
                        for part in parts:
                            text = part.get("text", "")
                            if text:
                                if not emitted:
                                    yield {"model": model}
                                emitted = True
                                yield {"token": text}
                    if emitted:
                        return
            except urllib.error.HTTPError as exc:
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", errors="ignore")[:240]
                except Exception:  # noqa: BLE001
                    pass
                self.last_error = f"gemini:{model} HTTP {exc.code} {detail}".strip()
                last_exc = RuntimeError(self.last_error)
                logger.warning("Gemini model '%s' failed (%s); trying fallback model.", model, self.last_error)
                if emitted:
                    return
            except Exception as exc:  # noqa: BLE001
                safe_msg = re.sub(r"key=[^&\s'\"]+", "key=***", str(exc))
                self.last_error = f"gemini:{model} {type(exc).__name__}: {safe_msg}"
                last_exc = exc
                logger.warning("Gemini model '%s' failed (%s); trying fallback model.", model, self.last_error)
                if emitted:
                    return
        if last_exc is not None:
            raise last_exc

    @staticmethod
    def _extractive_synthesize(bundle: MCPContextBundle) -> str:
        """Synthesize a structured, cited response directly from retrieved MCP facets."""
        parts: List[str] = []

        if bundle.is_ambiguous:
            parts.append(
                "Your query is brief, so here is the closest information across our support documents "
                "(let me know if you want details on a specific error code or procedure):"
            )

        for facet, chunks in bundle.contexts_by_facet.items():
            if not chunks:
                continue
            label = FACET_LABELS.get(facet, facet)
            source = chunks[0].metadata.get("source", "knowledge_base")
            lines = _extract_relevant_lines(bundle.query, chunks[0].content, max_lines=8)
            bullet_block = "\n".join(f"  {line}" if line.startswith("-") else f"  - {line}" for line in lines)
            parts.append(f"**{label}** ([{source}]):\n{bullet_block}")

        return "\n\n".join(parts)

    def generate_followups(self, query: str, answer: str) -> List[str]:
        """Generate up to 3 topic-specific follow-up questions for the current turn."""
        cleaned_q = query.strip()
        if not cleaned_q or cleaned_q.lower() in {"hi", "hello", "hey", "thanks", "thank you", "ok"}:
            return []

        prompt = (
            "Given the conversation turn below, suggest 3 concise, natural follow-up questions "
            "(maximum 60 characters each) strictly relevant to the exact topic discussed. "
            "Do NOT mention unrelated products or devices. Return ONLY a JSON array of 3 strings.\n\n"
            f"User: {cleaned_q[:300]}\n"
            f"Assistant: {answer[:600]}"
        )

        if self.settings.gemini_api_key and self.settings.llm_provider in {"auto", "gemini"}:
            for model in [self.settings.gemini_model, "gemini-flash-lite-latest", "gemini-3-flash-preview"]:
                if not model:
                    continue
                try:
                    url = (
                        f"https://generativelanguage.googleapis.com/v1beta/models/"
                        f"{model}:generateContent?key={self.settings.gemini_api_key}"
                    )
                    resp = _post_json(
                        url,
                        {
                            "contents": [{"parts": [{"text": prompt}]}],
                            "generationConfig": {"temperature": 0.4, "maxOutputTokens": 160},
                        },
                        timeout=7.0,
                    )
                    text = resp["candidates"][0]["content"]["parts"][0]["text"].strip()
                    parsed = self._parse_followup_json(text)
                    if parsed:
                        return parsed
                except Exception:  # noqa: BLE001
                    continue

        if self.settings.openai_api_key and self.settings.llm_provider in {"auto", "openai"}:
            try:
                resp = _post_json(
                    "https://api.openai.com/v1/chat/completions",
                    {
                        "model": self.settings.openai_model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.4,
                        "max_tokens": 160,
                    },
                    headers={"Authorization": f"Bearer {self.settings.openai_api_key}"},
                    timeout=7.0,
                )
                parsed = self._parse_followup_json(resp["choices"][0]["message"]["content"])
                if parsed:
                    return parsed
            except Exception:  # noqa: BLE001
                pass

        return self._topic_fallback_followups(cleaned_q)

    @staticmethod
    def _parse_followup_json(raw_text: str) -> List[str]:
        cleaned = re.sub(r"^```(?:json)?|```$", "", raw_text.strip(), flags=re.MULTILINE).strip()
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            match = re.search(r"\[[\s\S]*\]", cleaned)
            if not match:
                return []
            try:
                data = json.loads(match.group(0))
            except json.JSONDecodeError:
                return []
        if not isinstance(data, list):
            return []
        return [str(item).strip() for item in data if str(item).strip()][:3]

    @staticmethod
    def _topic_fallback_followups(query: str) -> List[str]:
        topic = re.sub(r"^(who is|what is|how do i|how to|tell me about|explain)\s+", "", query, flags=re.IGNORECASE).strip(" ?.!")
        if not topic or len(topic) > 48:
            return [
                "Can you explain that in more detail?",
                "What are the key takeaways?",
            ]
        return [
            f"Tell me more about {topic}",
            f"What are key details on {topic}?",
        ]
