from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .bm25 import RawKBChunk

_SECTION_RE = re.compile(r"^##\s+\[(?P<id>[a-z0-9_]+)\]\s+(?P<title>.+)$")


@dataclass(frozen=True)
class ClientRecord:
    client_id: str
    segment: str
    preferred_language: str
    default_currency: str
    markup_tier: str


@dataclass(frozen=True)
class ClientMarkupRecord:
    contract_id: str
    hotel: float
    flight: float
    valid_until: str


@dataclass(frozen=True)
class MarkupCatalog:
    version: str
    valid_from: str
    valid_until: str
    base_markups: dict[str, float]
    client_markups: dict[str, ClientMarkupRecord]


@dataclass(frozen=True)
class HotelLocation:
    id: str
    name: str
    aliases: list[str]
    city: str
    country: str
    timezone: str
    utc_offset: str
    local_tax_note: str


@dataclass(frozen=True)
class AirportLocation:
    iata: str
    city: str
    timezone: str
    utc_offset: str


class MarkupStore(Protocol):
    def load_catalog(self) -> MarkupCatalog: ...


class ClientStore(Protocol):
    def get_client(self, client_id: str) -> ClientRecord | None: ...


class LocationStore(Protocol):
    def list_hotels(self) -> list[HotelLocation]: ...
    def get_airport(self, iata: str) -> AirportLocation | None: ...


class KBStore(Protocol):
    def load_chunks(self) -> list[RawKBChunk]: ...


class JsonMarkupStore:
    """Файловый read-only адаптер версионированного справочника наценок."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def load_catalog(self) -> MarkupCatalog:
        raw = json.loads(self._path.read_text(encoding="utf-8"))
        client_markups = {
            client_id: ClientMarkupRecord(
                contract_id=item["contract_id"],
                hotel=float(item["hotel"]),
                flight=float(item["flight"]),
                valid_until=item["valid_until"],
            )
            for client_id, item in raw.get("client_markups", {}).items()
        }
        return MarkupCatalog(
            version=raw["version"],
            valid_from=raw["valid_from"],
            valid_until=raw["valid_until"],
            base_markups={k: float(v) for k, v in raw["base_markups"].items()},
            client_markups=client_markups,
        )


class JsonClientStore:
    """Файловый адаптер обезличенного реестра B2B-клиентов."""

    def __init__(self, path: Path) -> None:
        raw = json.loads(path.read_text(encoding="utf-8"))
        self._clients: dict[str, ClientRecord] = {
            client_id: ClientRecord(
                client_id=client_id,
                segment=item["segment"],
                preferred_language=item["preferred_language"],
                default_currency=item["default_currency"],
                markup_tier=item["markup_tier"],
            )
            for client_id, item in raw.get("clients", {}).items()
        }

    def get_client(self, client_id: str) -> ClientRecord | None:
        return self._clients.get(client_id)


class JsonLocationStore:
    """Файловый адаптер справочника отелей и IATA-аэропортов."""

    def __init__(self, path: Path) -> None:
        raw = json.loads(path.read_text(encoding="utf-8"))
        self._hotels = [
            HotelLocation(
                id=item["id"],
                name=item["name"],
                aliases=list(item.get("aliases", [])),
                city=item["city"],
                country=item["country"],
                timezone=item["timezone"],
                utc_offset=item["utc_offset"],
                local_tax_note=item["local_tax_note"],
            )
            for item in raw.get("hotels", [])
        ]
        self._airports = {
            code.upper(): AirportLocation(
                iata=code.upper(),
                city=item["city"],
                timezone=item["timezone"],
                utc_offset=item["utc_offset"],
            )
            for code, item in raw.get("airports", {}).items()
        }

    def list_hotels(self) -> list[HotelLocation]:
        return list(self._hotels)

    def get_airport(self, iata: str) -> AirportLocation | None:
        return self._airports.get(iata.upper())


class MarkdownKBStore:
    """Чанкер и загрузчик Markdown-документов базы знаний поставщиков по секциям `## [id]`."""

    def __init__(self, kb_dir: Path) -> None:
        self._kb_dir = kb_dir

    def load_chunks(self) -> list[RawKBChunk]:
        chunks: list[RawKBChunk] = []
        for md_file in sorted(self._kb_dir.glob("*.md")):
            doc_id = md_file.stem
            lines = md_file.read_text(encoding="utf-8").splitlines()
            current_id: str | None = None
            current_title: str | None = None
            buffer: list[str] = []

            def flush() -> None:
                if current_id is not None and current_title is not None:
                    text = "\n".join(buffer).strip()
                    if text:
                        chunks.append(
                            RawKBChunk(
                                chunk_id=current_id,
                                doc_id=doc_id,
                                title=current_title,
                                text=text,
                            )
                        )

            for line in lines:
                match = _SECTION_RE.match(line.strip())
                if match:
                    flush()
                    current_id = match.group("id")
                    current_title = match.group("title").strip()
                    buffer = []
                elif current_id is not None:
                    buffer.append(line)
            flush()
        return chunks
