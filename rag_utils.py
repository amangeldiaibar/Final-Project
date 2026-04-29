import json
import math
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader
from pypdf.errors import PdfReadError

load_dotenv()

WORD_RE = re.compile(r"[A-Za-z0-9']+")
INLINE_SOURCE_RE = re.compile(r"\s*\(?[A-Za-z0-9_\- ]+\.pdf,\s*page\s*\d+\)?", re.IGNORECASE)
BRACKETED_SOURCE_RE = re.compile(r"\[[^\]]+\.pdf\s*\(page\s*\d+\)\]", re.IGNORECASE)
DEFAULT_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
RULES_MODEL = os.getenv("GROQ_RULES_MODEL", DEFAULT_MODEL)
LINE_SPLIT_RE = re.compile(r"[\r\n]+")
WEEK_HEADER_RE = re.compile(r"weekly plan", re.IGNORECASE)
WEEK_LINE_RE = re.compile(
    r"^\s*(\d{1,2})\s+(Lecture\s*\d+\s*:?\s*.+|Midterm exam|Discussion.+|Final exam.+)$",
    re.IGNORECASE,
)


class GroqConfigurationError(RuntimeError):
    pass


def get_groq_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise GroqConfigurationError(
            "GROQ_API_KEY is missing. Add it to the project's .env file before using the chat assistants."
        )
    return Groq(api_key=api_key)


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in WORD_RE.findall(text)]


def chunk_text(text: str, chunk_size: int = 1100, overlap: int = 180) -> list[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    chunks = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        chunks.append(cleaned[start:end])
        if end == len(cleaned):
            break
        start = max(0, end - overlap)
    return chunks


def looks_like_hash_name(file_name: str) -> bool:
    stem = Path(file_name).stem
    return bool(re.fullmatch(r"[A-Za-z0-9]{20,}", stem))


def prettify_source_label(file_name: str) -> str:
    if looks_like_hash_name(file_name):
        return "SDU policy document"

    stem = Path(file_name).stem.replace("_", " ").replace("-", " ")
    stem = re.sub(r"\s+", " ", stem).strip()
    if not stem:
        return "SDU policy document"
    return stem.title()


def clean_rules_reply(text: str) -> str:
    cleaned = BRACKETED_SOURCE_RE.sub("", text)
    cleaned = INLINE_SOURCE_RE.sub("", cleaned)
    cleaned = re.sub(r"\n\s*\n\s*\n+", "\n\n", cleaned)
    return cleaned.strip()


def clean_assistant_reply(text: str) -> str:
    cleaned = text.replace("**", "")
    cleaned = cleaned.replace("\\(", "").replace("\\)", "")
    cleaned = cleaned.replace("\\[", "").replace("\\]", "")
    cleaned = cleaned.replace("\\*", "*")
    cleaned = cleaned.replace("·", "*")
    cleaned = cleaned.replace("ε", "epsilon")
    cleaned = cleaned.replace("π", "pi")
    cleaned = re.sub(r"\$(.+?)\$", r"\1", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


class RulesRAG:
    def __init__(self, document_paths: list[str], cache_path: Path):
        self.document_paths = [str(Path(path)) for path in document_paths if Path(path).exists()]
        self.cache_path = cache_path
        self.chunks: list[dict[str, Any]] = []
        self.idf: dict[str, float] = {}
        self.document_count = 0
        self.chunk_count = 0

    def ensure_index(self) -> None:
        if self.cache_path.exists():
            self._load_cache()
        if not self.chunks and self.document_paths:
            self._build_index()
        self.document_count = len({chunk["source"] for chunk in self.chunks})
        self.chunk_count = len(self.chunks)

    def _load_cache(self) -> None:
        try:
            with self.cache_path.open("r", encoding="utf-8") as source:
                payload = json.load(source)
            self.chunks = payload.get("chunks", [])
            self.idf = payload.get("idf", {})
        except (OSError, json.JSONDecodeError):
            self.chunks = []
            self.idf = {}

    def _build_index(self) -> None:
        chunks: list[dict[str, Any]] = []
        document_frequency: dict[str, int] = {}

        for pdf_path in self.document_paths:
            try:
                reader = PdfReader(pdf_path)
                pages = list(reader.pages)
            except (PdfReadError, ValueError, OSError):
                continue

            for page_number, page in enumerate(pages, start=1):
                page_text = page.extract_text() or ""
                for chunk in chunk_text(page_text):
                    tokens = tokenize(chunk)
                    if not tokens:
                        continue
                    token_counts: dict[str, int] = {}
                    unique_tokens = set()
                    for token in tokens:
                        token_counts[token] = token_counts.get(token, 0) + 1
                        unique_tokens.add(token)
                    for token in unique_tokens:
                        document_frequency[token] = document_frequency.get(token, 0) + 1
                    chunks.append(
                        {
                            "source": Path(pdf_path).name,
                            "page": page_number,
                            "text": chunk,
                            "token_counts": token_counts,
                            "length": len(tokens),
                        }
                    )

        total_chunks = max(len(chunks), 1)
        idf = {
            token: math.log((1 + total_chunks) / (1 + freq)) + 1
            for token, freq in document_frequency.items()
        }

        self.chunks = chunks
        self.idf = idf
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("w", encoding="utf-8") as target:
            json.dump({"chunks": self.chunks, "idf": self.idf}, target, ensure_ascii=False, indent=2)

    def search(self, query: str, limit: int = 4) -> list[dict[str, Any]]:
        query_tokens = tokenize(query)
        if not query_tokens or not self.chunks:
            return []

        query_counts: dict[str, int] = {}
        for token in query_tokens:
            query_counts[token] = query_counts.get(token, 0) + 1

        ranked: list[tuple[float, dict[str, Any]]] = []
        for chunk in self.chunks:
            score = 0.0
            for token, count in query_counts.items():
                if token in chunk["token_counts"]:
                    score += count * chunk["token_counts"][token] * self.idf.get(token, 1.0)
            if score > 0:
                score /= math.sqrt(max(chunk["length"], 1))
                ranked.append((score, chunk))

        ranked.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in ranked[:limit]]


def build_subject_context(subject: dict[str, Any]) -> str:
    weeks = []
    for week in subject.get("weeks", []):
        weeks.append(f"Week {week['week']}: {week['topic']} | focus: {week['goal']}")

    task_patterns = ", ".join(subject.get("task_patterns", []))
    professor_notes = ", ".join(subject.get("professor_notes", []))
    instructors = ", ".join(subject.get("instructors", []))

    return (
        f"Subject: {subject['name']} ({subject['code']})\n"
        f"Semester: {subject['semester_number']} - {subject['semester_title']}\n"
        f"Instructors in the dataset: {instructors}\n"
        f"Course overview: {subject['overview']}\n"
        f"Task patterns: {task_patterns}\n"
        f"Notes about teaching style and assignments: {professor_notes}\n"
        f"Weekly outline:\n" + "\n".join(weeks)
    )


def extract_first_json_block(text: str) -> str:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in model response.")
    return text[start : end + 1]


def normalize_study_library_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized = []
    for item in items:
        topic = item.get("topic", "").strip() or "Untitled topic"
        week = item.get("week")
        videos = []
        for raw_video in item.get("videos", [])[:3]:
            title = raw_video.get("title", "").strip() or "Recommended video"
            reason = raw_video.get("reason", "").strip() or "Relevant to the syllabus topic."
            query = raw_video.get("search_query", "").strip() or topic
            videos.append(
                {
                    "title": title,
                    "reason": reason,
                    "search_query": query,
                    "url": f"https://www.youtube.com/results?search_query={query.replace(' ', '+')}",
                }
            )
        normalized.append(
            {
                "week": week,
                "topic": topic,
                "videos": videos,
            }
        )
    return normalized


def clean_topic_text(topic: str) -> str:
    normalized = topic.replace("â€™", "'").strip()
    replacements = {
        "Gauss's L": "Gauss's Law",
        "Faraday's Low": "Faraday's Law",
        "Electromagnitive Waves": "Electromagnetic Waves",
    }
    return replacements.get(normalized, normalized)


def build_local_syllabus_fallback(syllabus_text: str, course: dict[str, Any]) -> dict[str, Any]:
    raw_lines = [line.strip(" -\t") for line in LINE_SPLIT_RE.split(syllabus_text)]
    cleaned_lines = []
    seen = set()
    for line in raw_lines:
        compact = re.sub(r"\s+", " ", line).strip()
        if len(compact) < 8:
            continue
        lowered = compact.lower()
        if lowered in seen:
            continue
        seen.add(lowered)
        cleaned_lines.append(compact)

    topic_lines = []
    weekly_topic_lines = []
    in_weekly_plan = False
    skip_tokens = ("assessment", "grading", "policy", "attendance", "instructor", "office", "email")
    for line in cleaned_lines:
        if WEEK_HEADER_RE.search(line):
            in_weekly_plan = True
            continue
        if in_weekly_plan:
            weekly_match = WEEK_LINE_RE.match(line)
            if weekly_match:
                week_no = int(weekly_match.group(1))
                topic = weekly_match.group(2)
                topic = re.sub(r"^Lecture\s*\d+\s*:?\s*", "", topic, flags=re.IGNORECASE).strip()
                weekly_topic_lines.append((week_no, clean_topic_text(topic)))
                continue
        if any(token in line.lower() for token in skip_tokens):
            continue
        if in_weekly_plan:
            continue
        if len(topic_lines) < 12:
            topic_lines.append(line)

    if weekly_topic_lines:
        topic_lines = weekly_topic_lines
    elif not topic_lines:
        topic_lines = [
            (1, f"Introduction to {course['name']}"),
            (2, f"Core concepts in {course['name']}"),
            (3, f"Applied practice for {course['name']}"),
        ]
    elif isinstance(topic_lines[0], str):
        topic_lines = [(index, topic) for index, topic in enumerate(topic_lines, start=1)]

    week_map = []
    study_library = []
    for week_no, topic in topic_lines:
        normalized_topic = clean_topic_text(topic[:90].rstrip(".,;:"))
        goal = f"Understand and discuss the main ideas of {normalized_topic.lower()}."
        week_map.append(
            {
                "week": week_no,
                "topic": normalized_topic,
                "goal": goal,
            }
        )
        query_base = f"{course['name']} {normalized_topic}"
        study_library.append(
            {
                "week": week_no,
                "topic": normalized_topic,
                "videos": [
                    {
                        "title": f"{normalized_topic} explained",
                        "reason": "Good first-pass explainer for the syllabus topic.",
                        "search_query": query_base,
                        "url": f"https://www.youtube.com/results?search_query={query_base.replace(' ', '+')}",
                    },
                    {
                        "title": f"{normalized_topic} examples",
                        "reason": "Useful for seeing the topic in worked examples.",
                        "search_query": f"{query_base} examples",
                        "url": f"https://www.youtube.com/results?search_query={(query_base + ' examples').replace(' ', '+')}",
                    },
                    {
                        "title": f"{normalized_topic} practice",
                        "reason": "Helpful for revision and test preparation.",
                        "search_query": f"{query_base} practice",
                        "url": f"https://www.youtube.com/results?search_query={(query_base + ' practice').replace(' ', '+')}",
                    },
                ],
            }
        )

    overview = (
        f"{course['name']} is organized around the published syllabus topics and weekly progression. "
        f"This draft was generated automatically and can be refined by the teacher."
    )
    return {
        "overview": overview,
        "week_map": week_map,
        "study_library": study_library,
    }


def generate_course_content_from_syllabus(syllabus_text: str, course: dict[str, Any]) -> dict[str, Any]:
    if not syllabus_text.strip():
        return build_local_syllabus_fallback(course["name"], course)

    truncated_text = syllabus_text[:18000]
    system_prompt = (
        "You help university teachers turn a syllabus into structured course content. "
        "Return valid JSON only. "
        "You must produce three fields: overview, week_map, study_library. "
        "week_map must be an array of objects with keys week, topic, goal. "
        "study_library must be an array of objects with keys week, topic, videos. "
        "Each videos array must contain exactly 3 objects with keys title, reason, search_query. "
        "Use the syllabus to infer the likely weekly structure. "
        "Keep descriptions concise and practical. "
        "Do not include markdown fences."
    )
    user_prompt = (
        f"Course code: {course['code']}\n"
        f"Course name: {course['name']}\n"
        f"Semester: {course['semester_number']}\n\n"
        f"Syllabus text:\n{truncated_text}\n\n"
        "Return JSON in this shape:\n"
        "{\n"
        '  "overview": "short course summary",\n'
        '  "week_map": [{"week": 1, "topic": "Topic", "goal": "Goal"}],\n'
        '  "study_library": [{"week": 1, "topic": "Topic", "videos": [{"title": "Video", "reason": "Why relevant", "search_query": "search words"}]}]\n'
        "}"
    )

    try:
        client = get_groq_client()
        response = client.chat.completions.create(
            model=DEFAULT_MODEL,
            temperature=0.3,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        raw = response.choices[0].message.content or "{}"
        payload = json.loads(extract_first_json_block(raw))

        week_map = []
        for item in payload.get("week_map", []):
            try:
                week_number = int(item.get("week", len(week_map) + 1))
            except (TypeError, ValueError):
                week_number = len(week_map) + 1
            week_map.append(
                {
                    "week": week_number,
                    "topic": (item.get("topic", "") or "Untitled week").strip(),
                    "goal": (item.get("goal", "") or "Teacher can refine this goal manually.").strip(),
                }
            )

        result = {
            "overview": (payload.get("overview", "") or f"{course['name']} course overview generated from the uploaded syllabus.").strip(),
            "week_map": week_map,
            "study_library": normalize_study_library_items(payload.get("study_library", [])),
        }
        if result["week_map"] or result["study_library"]:
            return result
    except Exception:
        pass

    return build_local_syllabus_fallback(syllabus_text, course)


def ask_assistant(query: str, subject: dict[str, Any]) -> str:
    client = get_groq_client()
    system_prompt = (
        "You are SDU Assistant for one specific course. "
        "Answer in a helpful student-friendly way. "
        "Always answer in English only, even if the user asks in Russian, Kazakh, or any other language. "
        "Use only the provided course dataset when talking about instructors, task style, deadlines, or weekly topics. "
        "If the dataset does not contain a fact, clearly say that the dataset does not specify it. "
        "You may still explain the academic concept itself if the user asks about theory. "
        "Prefer concise answers with 1-2 practical suggestions. "
        "Do not use LaTeX, markdown bold, markdown bullets, or math delimiters. "
        "Write formulas in clean plain text, for example: E = k q / r^2."
    )
    subject_context = build_subject_context(subject)

    response = client.chat.completions.create(
        model=DEFAULT_MODEL,
        temperature=0.4,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "system", "content": subject_context},
            {"role": "user", "content": query},
        ],
    )
    return clean_assistant_reply(response.choices[0].message.content or "No response returned.")


def ask_rules(query: str, rag: RulesRAG) -> dict[str, Any]:
    rag.ensure_index()
    matches = rag.search(query, limit=4)
    if not matches:
        return {
            "reply": "I could not find a relevant rule in the indexed documents yet. Try a more specific question or check that the PDF folder is configured.",
            "sources": [],
        }

    client = get_groq_client()
    context_blocks = []
    sources = []
    for match in matches:
        source_label = f"{match['source']} (page {match['page']})"
        context_blocks.append(f"[{source_label}]\n{match['text']}")
        sources.append(source_label)

    system_prompt = (
        "You are the SDU Rules and Regulations assistant. "
        "Answer only from the retrieved policy excerpts. "
        "If the context is insufficient, say that clearly. "
        "Never include file names, PDF names, page markers, paths, or citation brackets inside the answer body. "
        "Write a clean student-facing answer in normal prose or short bullet points only."
    )

    response = client.chat.completions.create(
        model=RULES_MODEL,
        temperature=0.2,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "system", "content": "\n\n".join(context_blocks)},
            {"role": "user", "content": query},
        ],
    )
    unique_labels = []
    seen_labels = set()
    for match in matches:
        label = prettify_source_label(match["source"])
        if label not in seen_labels:
            unique_labels.append(label)
            seen_labels.add(label)

    return {
        "reply": clean_rules_reply(response.choices[0].message.content or "No response returned."),
        "sources": unique_labels,
        "source_count": len(matches),
    }
