"""Versioned translation checkpoints; no credentials or prompts are persisted."""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import uuid
from urllib.parse import urlsplit, urlunsplit
from pathlib import Path
from typing import Any, Callable, Iterable

from .llm.providers import SUPPORTED_LLM_TYPES, normalize_llm_type


SETTING_LIMITS = {
    "max_output_tokens": (1, 131072), "chunk_size": (1, 100),
    "max_source_chars": (1, 100000), "max_requests_per_chunk": (1, 64), "max_split_depth": (0, 8),
    "timeout_seconds": (1, 3600), "max_retries": (0, 10), "concurrency": (1, 8),
}
SUPPORTED_REFUSAL_POLICIES = frozenset({"stop", "split_and_keep_source"})


def validate_translation_settings(config: dict[str, Any]) -> None:
    for key, (low, high) in SETTING_LIMITS.items():
        value = config.get(key)
        if key in config and (isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high):
            raise ValueError(f"translation.{key} 必须为 {low}–{high} 的整数")
    if "refusal_policy" in config:
        policy = str(config.get("refusal_policy") or "").strip()
        if policy not in SUPPORTED_REFUSAL_POLICIES:
            raise ValueError("translation.refusal_policy 必须为 stop 或 split_and_keep_source")


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def legacy_fingerprint(segments: list[dict[str, Any]], config: dict[str, Any]) -> str:
    return digest({"version": 1, "texts": [item["text"] for item in segments],
                   "config": {key: value for key, value in config.items() if key != "api_key"}})


def _read(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def _atomic_write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(value, ensure_ascii=False, indent=2)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp")
    replaced = False
    try:
        temporary.write_text(serialized, encoding="utf-8")
        # SMB/CIFS shares can transiently return EACCES (PermissionError) when renaming over
        # a file briefly held open by a concurrent reader (e.g. resume-check polling or NAS oplock).
        for attempt in range(5):
            try:
                temporary.replace(path)
                replaced = True
                return
            except PermissionError:
                if attempt < 4:
                    time.sleep(0.05 * (attempt + 1))
                    continue
        # Fallback: write in-place so translation progress is not lost on persistent SMB lock contention.
        path.write_text(serialized, encoding="utf-8")
    finally:
        if not replaced:
            try:
                temporary.unlink()
            except OSError:
                pass


class TranslationCheckpoint:
    def __init__(self, path: Path, segments: list[dict[str, Any]], config: dict[str, Any],
                 prompt: Callable[[str], str], validate: Callable[[str, Any, str], bool], *, preserve: bool = True):
        self._lock = threading.RLock()
        self.path = path
        self.archive_dir = path.parent / "translation_cache"
        self.segments = segments
        self.source_fingerprint = digest([str(item["text"]) for item in segments])
        self.validate = validate
        provider = normalize_llm_type(config.get("llm_type"))
        base = str(config.get("api_base_url") or SUPPORTED_LLM_TYPES[provider]["default_base_url"]).rstrip("/")
        if provider in {"openai-compatible", "openai-chat", "openai-responses", "lmstudio"} and not base.endswith("/v1"):
            base += "/v1"
        parsed = urlsplit(base)
        base = urlunsplit((parsed.scheme.lower(), parsed.netloc.lower(), parsed.path, parsed.query, ""))
        self.fingerprints = {language: digest({"version": 2, "source": self.source_fingerprint,
            "language": language, "provider": provider, "endpoint": base, "model": config.get("model"),
            "prompt": prompt(language), "sampling_version": 1}) for language in config["target_languages"]}
        saved = _read(path)
        if saved.get("schema_version") == 2 and (not isinstance(saved.get("language_fingerprints"), dict)
                                                or not isinstance(saved.get("languages"), dict)):
            if preserve:
                _atomic_write(self.archive_dir / f"invalid-{digest(saved)}.json", saved)
            saved = {}
        legacy_valid = bool(saved) and saved.get("schema_version") is None and saved.get("fingerprint") == legacy_fingerprint(segments, config)
        self.cache_reason = "new"
        if saved:
            if saved.get("schema_version") == 2:
                # Archive each language before replacing the active configuration.
                identities = saved.get("language_fingerprints", {})
                for language, fingerprint in identities.items():
                    if isinstance(fingerprint, str) and len(fingerprint) == 64 and all(c in "0123456789abcdef" for c in fingerprint):
                        records = saved.get("languages", {}).get(language, {})
                        if preserve:
                            _atomic_write(self.archive_dir / f"{fingerprint}.json", {"fingerprint": fingerprint, "records": records})
                self.cache_reason = "compatible" if all(identities.get(lang) == fp for lang, fp in self.fingerprints.items()) else "semantic_config_changed"
            else:
                # Keep legacy data even when its source/config identity cannot be proved.
                if preserve:
                    _atomic_write(self.archive_dir / f"legacy-{digest(saved)}.json", saved)
                self.cache_reason = "legacy_migrated" if legacy_valid else "legacy_identity_unknown"
        self.progress: dict[str, Any] = {"schema_version": 2, "source_fingerprint": self.source_fingerprint,
            "language_fingerprints": self.fingerprints, "languages": {}, "cache_reason": self.cache_reason}
        self.cached: dict[str, dict[int, str]] = {}
        for language, fingerprint in self.fingerprints.items():
            if legacy_valid or (saved.get("schema_version") == 2 and saved.get("language_fingerprints", {}).get(language) == fingerprint):
                records = saved.get("languages", {}).get(language, {})
            else:
                archived = _read(self.archive_dir / f"{fingerprint}.json")
                records = archived.get("records", {}) if archived.get("fingerprint") == fingerprint else {}
            records = records if isinstance(records, dict) else {}
            self.cached[language] = {}
            fresh = {}
            for index, segment in enumerate(segments):
                record = records.get(str(index), {})
                source_hash = digest(str(segment["text"]))
                if (isinstance(record, dict) and record.get("status") == "translated"
                        and (legacy_valid or record.get("source_hash") == source_hash)
                        and validate(str(segment["text"]), record.get("text"), language)):
                    self.cached[language][index] = record["text"]
                    fresh[str(index)] = {"status": "translated", "text": record["text"], "source_hash": source_hash}
                else:
                    fresh[str(index)] = {"status": "pending", "source_hash": source_hash}
            self.progress["languages"][language] = fresh

    def save(self) -> None:
        with self._lock:
            _atomic_write(self.path, self.progress)

    def record(self, language: str, index: int, text: str) -> None:
        self.record_batch(language, [(index, text)])

    def record_batch(self, language: str, items: Iterable[tuple[int, str]]) -> int:
        with self._lock:
            language_cache = self.cached.setdefault(language, {})
            language_progress = self.progress["languages"].setdefault(language, {})
            updated = 0
            for index, text in items:
                key = str(index)
                existing = language_progress.get(key)
                if (language_cache.get(index) == text
                        and isinstance(existing, dict)
                        and existing.get("status") == "translated"
                        and existing.get("text") == text):
                    continue
                language_cache[index] = text
                language_progress[key] = {
                    "status": "translated",
                    "text": text,
                    "source_hash": digest(str(self.segments[index]["text"])),
                }
                updated += 1
            if updated:
                _atomic_write(self.path, self.progress)
            return updated

    def fail_pending(self, language: str) -> None:
        with self._lock:
            for record in self.progress["languages"][language].values():
                if record["status"] != "translated":
                    record["status"] = "failed"
            _atomic_write(self.path, self.progress)
