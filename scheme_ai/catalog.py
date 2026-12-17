"""Load the reviewed public JSON snapshot and prepare searchable text."""
import hashlib
import json
import re
import textwrap
from pathlib import Path
from functools import lru_cache
from dataclasses import dataclass
from urllib.parse import urlsplit


@dataclass(frozen=True)
class Record:
    id: str
    kind: str
    title: str
    data: dict


@lru_cache(maxsize=1)
def load_catalog():
    records = []
    root=Path(__file__).resolve().parents[1]/"data"
    for table,kind,title_key in (("schemes","scheme","name"),("vacancies","vacancy","title")):
        payload=json.loads((root/(table+".json")).read_text(encoding="utf-8"))
        if not isinstance(payload,list):
            raise ValueError("Invalid public catalog.")
        prefix="SCH" if kind=="scheme" else "VAC"
        for data in payload:
            if data.get("status")=="demo":continue
            record_id=data.get("id")
            title=data.get(title_key)
            if not isinstance(record_id,str) or not re.fullmatch(prefix+r"\d+",record_id):
                raise ValueError("Invalid catalog record ID.")
            if not isinstance(title,str) or not title.strip():
                raise ValueError("Missing title for "+record_id)
            records.append(Record(record_id,kind,title,data))
    records.sort(key=lambda r:r.id)
    if not records or len({r.id for r in records})!=len(records):
        raise ValueError("Empty catalog or duplicate records.")
    return tuple(records)


def catalog_hash(records):
    payload = [
        {"id": r.id, "kind": r.kind, "data": r.data}
        for r in sorted(records, key=lambda r: r.id)
    ]
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


def readable(value):
    if isinstance(value, list):
        return "; ".join(readable(item) for item in value)
    if isinstance(value, dict):
        return "; ".join(f"{k.replace('_', ' ')}: {readable(v)}" for k, v in value.items())
    if value is None:
        return "Not recorded"
    return str(value)


# Each searchable chunk includes the record title and a specific topic.
# Full records are retrieved from the approved snapshot after semantic search.
SECTIONS = {
    "Overview": (
        "category", "state", "location", "government", "ministry", "organisation",
        "employment_type", "description",
    ),
    "Eligibility": (
        "education", "qualification", "eligibility", "min_age", "max_age",
        "employment_status", "max_family_income", "min_experience_years",
        "eligibility_check",
    ),
    "Benefits and vacancies": (
        "benefits", "max_loan_amount", "collateral_required", "pay", "total_vacancies",
    ),
    "Application and documents": (
        "required_documents", "application_process", "selection_process",
        "application_start", "application_end", "application_end_time_ist",
        "application_status", "exam_date", "advertisement_no",
    ),
    "Important conditions": ("notes", "verification_notes"),
}


def make_chunks(records):
    for record in records:
        # Short passages reduce truncation by the embedding model.
        prefix = f"{record.kind.title()}: {record.title[:180]} [{record.id}]"
        for section, keys in SECTIONS.items():
            fields = []
            for key in keys:
                value = record.data.get(key)
                if value is None or value == [] or value == "" or value == {}:
                    continue
                fields.append(f"{key.replace('_', ' ').capitalize()}: {readable(value)}")
            if not fields:
                continue
            for index, part in enumerate(textwrap.wrap(
                " | ".join(fields), width=520, break_long_words=True
            )):
                chunk_id = f"{record.id}-{section.lower().replace(' ', '-')}-{index}"
                yield chunk_id, f"{prefix}\n{section}: {part}", {
                    "record_id": record.id,
                    "record_type": record.kind,
                    "section": section,
                }


def vacancy_status(record):
    from database.vacancy_status import get_vacancy_status
    return get_vacancy_status(record.data)


def valid_count(value):
    return type(value) is int and value >= 0


def catalog_summary(records):
    jobs = [r for r in records if r.kind == "vacancy"]
    open_jobs = [r for r in jobs if vacancy_status(r) == "open"]
    return {
        "scheme_records": sum(r.kind == "scheme" for r in records),
        "recruitment_listings": len(jobs),
        "open_listings_from_saved_notices": len(open_jobs),
        "known_advertised_openings_in_open_listings": sum(
            r.data["total_vacancies"] for r in open_jobs
            if valid_count(r.data.get("total_vacancies"))
        ),
        "open_listings_without_confirmed_count": sum(
            not valid_count(r.data.get("total_vacancies")) for r in open_jobs
        ),
        "limits": "Saved catalog only; counts may include internships and training seats. Not live official portal data.",
    }


def record_for_prompt(record):
    data = dict(record.data)
    if record.kind == "vacancy":
        data["runtime_status_from_saved_notice"] = vacancy_status(record)
    return {
        "record_id": record.id,
        "record_type": record.kind,
        "data": data,
    }


def valid_url(value):
    if not isinstance(value, str):
        return None
    if any(c.isspace() or c in "<>()" for c in value):
        return None
    try:
        url = urlsplit(value)
        if url.scheme in {"http", "https"} and url.hostname and not url.username:
            return value
    except ValueError:
        pass
    return None
