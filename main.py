import hashlib
import json
import os
import re
import secrets
import sqlite3
import zipfile
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from pypdf import PdfReader
from starlette.middleware.sessions import SessionMiddleware

from rag_utils import (
    GroqConfigurationError,
    RulesRAG,
    ask_assistant,
    ask_rules,
    generate_course_content_from_syllabus,
)

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"
UPLOADS_DIR = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "users.db"
CURRICULUM_PATH = DATA_DIR / "sdu_assistant.json"
DEFAULT_RULES_DIR = DATA_DIR / "rules"
DEFAULT_PROGRAM_ID = "computer-science"
ADMIN_EMAIL = os.getenv("ADMIN_EMAIL", "admin@sdu.local")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "").strip()
ADMIN_NAME = os.getenv("ADMIN_NAME", "SDU Portal Admin")
SUPPORTED_SYLLABUS_EXTENSIONS = {".pdf", ".docx"}


class ChatRequest(BaseModel):
    message: str
    subject_id: str | None = None


def get_connection() -> sqlite3.Connection:
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    derived = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
    return f"{salt.hex()}${derived.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt_hex, hash_hex = stored_hash.split("$", maxsplit=1)
        check = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            bytes.fromhex(salt_hex),
            200_000,
        )
        return check.hex() == hash_hex
    except ValueError:
        return False


def init_db() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    UPLOADS_DIR.mkdir(exist_ok=True)

    with get_connection() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                full_name TEXT DEFAULT '',
                profession_id TEXT DEFAULT 'computer-science',
                current_semester INTEGER DEFAULT 1,
                role TEXT DEFAULT 'student',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS teacher_courses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                teacher_user_id INTEGER NOT NULL,
                course_id TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(teacher_user_id, course_id)
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS course_content (
                course_id TEXT PRIMARY KEY,
                teacher_user_id INTEGER,
                syllabus_filename TEXT DEFAULT '',
                syllabus_path TEXT DEFAULT '',
                syllabus_text TEXT DEFAULT '',
                overview TEXT DEFAULT '',
                week_map_json TEXT DEFAULT '[]',
                study_library_json TEXT DEFAULT '[]',
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS news_posts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                summary TEXT NOT NULL,
                tag TEXT DEFAULT 'Campus',
                body TEXT DEFAULT '',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                author_user_id INTEGER
            )
            """
        )
        connection.commit()

    ensure_admin_account()


def ensure_admin_account() -> None:
    if not ADMIN_PASSWORD:
        raise RuntimeError("ADMIN_PASSWORD is missing. Add it to the project's .env file before starting the app.")

    with get_connection() as connection:
        row = connection.execute(
            "SELECT id FROM users WHERE email = ?",
            (ADMIN_EMAIL.lower().strip(),),
        ).fetchone()
        password_hash = hash_password(ADMIN_PASSWORD)
        if row:
            connection.execute(
                """
                UPDATE users
                SET password_hash = ?, full_name = ?, profession_id = ?, current_semester = 0, role = 'admin'
                WHERE id = ?
                """,
                (password_hash, ADMIN_NAME, DEFAULT_PROGRAM_ID, row["id"]),
            )
        else:
            connection.execute(
                """
                INSERT INTO users(email, password_hash, full_name, profession_id, current_semester, role)
                VALUES(?, ?, ?, ?, 0, 'admin')
                """,
                (ADMIN_EMAIL.lower().strip(), password_hash, ADMIN_NAME, DEFAULT_PROGRAM_ID),
            )
        connection.commit()


def load_curriculum() -> dict[str, Any]:
    with CURRICULUM_PATH.open("r", encoding="utf-8") as source:
        return json.load(source)


def is_placeholder_course(course: dict[str, Any]) -> bool:
    code = course.get("code", "")
    name = course.get("name", "")
    if "XXX" in code.upper():
        return True
    if "ELECTIVE" in name.upper():
        return True
    if "GENERAL EDUCATION COMPONENT" in name.upper():
        return True
    return False


def build_course_index(catalog: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    semesters = catalog.get("semesters", [])
    course_index: dict[str, dict[str, Any]] = {}
    for semester in semesters:
        for course in semester.get("courses", []):
            item = dict(course)
            item["semester_number"] = semester["number"]
            item["semester_title"] = semester["title"]
            item["assistant_enabled"] = not is_placeholder_course(item)
            course_index[item["id"]] = item
    return semesters, course_index


def get_user_by_email(email: str) -> dict[str, Any] | None:
    with get_connection() as connection:
        row = connection.execute(
            """
            SELECT id, email, password_hash, full_name, profession_id, current_semester, role, created_at
            FROM users
            WHERE email = ?
            """,
            (email.lower().strip(),),
        ).fetchone()
    return dict(row) if row else None


def get_user_by_id(user_id: int) -> dict[str, Any] | None:
    with get_connection() as connection:
        row = connection.execute(
            """
            SELECT id, email, password_hash, full_name, profession_id, current_semester, role, created_at
            FROM users
            WHERE id = ?
            """,
            (user_id,),
        ).fetchone()
    return dict(row) if row else None


def authenticate_user(email: str, password: str) -> dict[str, Any] | None:
    user = get_user_by_email(email)
    if not user:
        return None
    if not verify_password(password, user["password_hash"]):
        return None
    return user


def create_portal_user(full_name: str, email: str, password: str, role: str, semester: int) -> str | None:
    try:
        with get_connection() as connection:
            connection.execute(
                """
                INSERT INTO users(email, password_hash, full_name, profession_id, current_semester, role)
                VALUES(?, ?, ?, ?, ?, ?)
                """,
                (
                    email.lower().strip(),
                    hash_password(password),
                    full_name.strip(),
                    DEFAULT_PROGRAM_ID,
                    max(0, min(8, semester)) if role == "student" else 0,
                    role,
                ),
            )
            connection.commit()
        return None
    except sqlite3.IntegrityError:
        return "A user with this email already exists."


def reset_user_password(user_id: int, new_password: str) -> str | None:
    if len(new_password.strip()) < 6:
        return "Password must contain at least 6 characters."
    with get_connection() as connection:
        row = connection.execute("SELECT id, role FROM users WHERE id = ?", (user_id,)).fetchone()
        if not row:
            return "User not found."
        if row["role"] == "admin":
            return "Admin password cannot be reset from this panel."
        connection.execute(
            "UPDATE users SET password_hash = ? WHERE id = ?",
            (hash_password(new_password.strip()), user_id),
        )
        connection.commit()
    return None


def delete_portal_user(user_id: int) -> str | None:
    with get_connection() as connection:
        row = connection.execute("SELECT id, role FROM users WHERE id = ?", (user_id,)).fetchone()
        if not row:
            return "User not found."
        if row["role"] == "admin":
            return "Admin account cannot be deleted."
        connection.execute("DELETE FROM teacher_courses WHERE teacher_user_id = ?", (user_id,))
        connection.execute("UPDATE course_content SET teacher_user_id = NULL WHERE teacher_user_id = ?", (user_id,))
        connection.execute("DELETE FROM news_posts WHERE author_user_id = ?", (user_id,))
        connection.execute("DELETE FROM users WHERE id = ?", (user_id,))
        connection.commit()
    return None


def list_users_by_role(role: str) -> list[dict[str, Any]]:
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT id, full_name, email, current_semester, role, created_at
            FROM users
            WHERE role = ?
            ORDER BY full_name COLLATE NOCASE ASC, email COLLATE NOCASE ASC
            """,
            (role,),
        ).fetchall()
    return [dict(row) for row in rows]


def advance_all_students() -> None:
    with get_connection() as connection:
        connection.execute(
            """
            UPDATE users
            SET current_semester = CASE
                WHEN current_semester < 8 THEN current_semester + 1
                ELSE 8
            END
            WHERE role = 'student'
            """
        )
        connection.commit()


def assign_teacher_course(teacher_id: int, course_id: str) -> str | None:
    teacher = get_user_by_id(teacher_id)
    if not teacher or teacher["role"] != "teacher":
        return "Selected user is not a teacher."
    try:
        with get_connection() as connection:
            connection.execute(
                "INSERT INTO teacher_courses(teacher_user_id, course_id) VALUES(?, ?)",
                (teacher_id, course_id),
            )
            connection.commit()
        return None
    except sqlite3.IntegrityError:
        return "This course is already assigned to that teacher."


def remove_teacher_assignment(assignment_id: int) -> str | None:
    with get_connection() as connection:
        row = connection.execute(
            "SELECT id, course_id FROM teacher_courses WHERE id = ?",
            (assignment_id,),
        ).fetchone()
        if not row:
            return "Assignment not found."
        connection.execute("DELETE FROM teacher_courses WHERE id = ?", (assignment_id,))
        connection.commit()
    return None


def get_teacher_courses(teacher_id: int) -> list[str]:
    with get_connection() as connection:
        rows = connection.execute(
            "SELECT course_id FROM teacher_courses WHERE teacher_user_id = ? ORDER BY course_id ASC",
            (teacher_id,),
        ).fetchall()
    return [row["course_id"] for row in rows]


def build_teacher_course_cards(teacher_id: int, course_index: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    cards = []
    for course_id in get_teacher_courses(teacher_id):
        course = course_index.get(course_id)
        if course:
            content = get_course_content(course_id) or {}
            item = dict(course)
            item["has_syllabus"] = bool(content.get("syllabus_path"))
            item["has_week_map"] = bool(content.get("week_map"))
            item["has_study_library"] = bool(content.get("study_library"))
            cards.append(item)
    cards.sort(key=lambda item: (item["semester_number"], item["code"]))
    return cards


def get_all_teacher_assignments(course_index: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT tc.id, tc.course_id, u.full_name, u.email, u.id as teacher_id
            FROM teacher_courses tc
            JOIN users u ON u.id = tc.teacher_user_id
            ORDER BY u.full_name COLLATE NOCASE ASC, tc.course_id ASC
            """
        ).fetchall()
    assignments = []
    for row in rows:
        course = course_index.get(row["course_id"])
        assignments.append(
            {
                "id": row["id"],
                "course_id": row["course_id"],
                "course_name": course["name"] if course else row["course_id"],
                "course_code": course["code"] if course else "",
                "teacher_name": row["full_name"],
                "teacher_email": row["email"],
                "teacher_id": row["teacher_id"],
            }
        )
    return assignments


def save_news_post(title: str, summary: str, tag: str, body: str, author_user_id: int) -> None:
    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO news_posts(title, summary, tag, body, author_user_id)
            VALUES(?, ?, ?, ?, ?)
            """,
            (title.strip(), summary.strip(), tag.strip() or "Campus", body.strip(), author_user_id),
        )
        connection.commit()


def delete_news_post(post_id: int, actor_role: str, actor_user_id: int) -> str | None:
    with get_connection() as connection:
        row = connection.execute(
            "SELECT id, author_user_id FROM news_posts WHERE id = ?",
            (post_id,),
        ).fetchone()
        if not row:
            return "News post not found."
        if actor_role == "news_editor" and row["author_user_id"] != actor_user_id:
            return "You can delete only your own posts."
        connection.execute("DELETE FROM news_posts WHERE id = ?", (post_id,))
        connection.commit()
    return None


def get_news_posts() -> list[dict[str, Any]]:
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT n.id, n.title, n.summary, n.tag, n.body, n.created_at, u.full_name
            FROM news_posts n
            LEFT JOIN users u ON u.id = n.author_user_id
            ORDER BY n.created_at DESC, n.id DESC
            """
        ).fetchall()
    items = []
    for row in rows:
        created_at = row["created_at"]
        try:
            dt = datetime.fromisoformat(created_at)
            date_label = dt.strftime("%b %d")
        except Exception:
            date_label = created_at
        items.append(
            {
                "id": row["id"],
                "title": row["title"],
                "summary": row["summary"],
                "tag": row["tag"],
                "body": row["body"],
                "date": date_label,
                "author": row["full_name"] or "News editor",
            }
        )
    return items


def syllabus_upload_dir(course_id: str) -> Path:
    folder = UPLOADS_DIR / course_id
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def sanitize_filename(name: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-")
    return safe or "uploaded-file"


def extract_text_from_pdf(path: Path) -> str:
    try:
        reader = PdfReader(str(path))
    except Exception:
        return ""
    texts = []
    for page in reader.pages:
        texts.append(page.extract_text() or "")
    return "\n".join(texts).strip()


def extract_text_from_docx(path: Path) -> str:
    try:
        with zipfile.ZipFile(path) as archive:
            xml = archive.read("word/document.xml").decode("utf-8", errors="ignore")
    except Exception:
        return ""
    text = re.sub(r"<.*?>", " ", xml)
    return re.sub(r"\s+", " ", text).strip()


def extract_syllabus_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return extract_text_from_pdf(path)
    if suffix == ".docx":
        return extract_text_from_docx(path)
    return ""


def get_course_content(course_id: str) -> dict[str, Any] | None:
    with get_connection() as connection:
        row = connection.execute(
            """
            SELECT course_id, teacher_user_id, syllabus_filename, syllabus_path, syllabus_text,
                   overview, week_map_json, study_library_json, updated_at
            FROM course_content
            WHERE course_id = ?
            """,
            (course_id,),
        ).fetchone()
    if not row:
        return None
    item = dict(row)
    item["week_map"] = json.loads(item["week_map_json"] or "[]")
    item["study_library"] = json.loads(item["study_library_json"] or "[]")
    return item


def save_course_content(
    course_id: str,
    teacher_user_id: int,
    syllabus_filename: str,
    syllabus_path: str,
    syllabus_text: str,
    overview: str,
    week_map: list[dict[str, Any]],
    study_library: list[dict[str, Any]],
) -> None:
    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO course_content(
                course_id, teacher_user_id, syllabus_filename, syllabus_path, syllabus_text,
                overview, week_map_json, study_library_json, updated_at
            )
            VALUES(?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(course_id) DO UPDATE SET
                teacher_user_id = excluded.teacher_user_id,
                syllabus_filename = excluded.syllabus_filename,
                syllabus_path = excluded.syllabus_path,
                syllabus_text = excluded.syllabus_text,
                overview = excluded.overview,
                week_map_json = excluded.week_map_json,
                study_library_json = excluded.study_library_json,
                updated_at = CURRENT_TIMESTAMP
            """,
            (
                course_id,
                teacher_user_id,
                syllabus_filename,
                syllabus_path,
                syllabus_text,
                overview,
                json.dumps(week_map, ensure_ascii=False, indent=2),
                json.dumps(study_library, ensure_ascii=False, indent=2),
            ),
        )
        connection.commit()


def get_session_user(request: Request) -> dict[str, Any] | None:
    email = request.session.get("user_email")
    if not email:
        return None
    return {
        "id": request.session.get("user_id"),
        "email": email,
        "full_name": request.session.get("full_name", ""),
        "role": request.session.get("role", "student"),
        "profession_id": request.session.get("profession_id", DEFAULT_PROGRAM_ID),
        "profession_name": request.session.get("profession_name", "Computer Science"),
        "current_semester": request.session.get("current_semester", 1),
    }


def default_landing_for_role(user: dict[str, Any] | None) -> str:
    if not user:
        return "/"
    return {
        "admin": "/admin",
        "teacher": "/teacher",
        "news_editor": "/news-editor",
        "student": "/curriculum",
    }.get(user["role"], "/")


def login_required(request: Request, destination: str) -> RedirectResponse | None:
    if get_session_user(request):
        return None
    return RedirectResponse(url=f"/login?next={quote(destination)}", status_code=303)


def role_required(request: Request, expected_role: str, destination: str) -> RedirectResponse | None:
    redirect = login_required(request, destination)
    if redirect:
        return redirect
    user = get_session_user(request)
    if user and user["role"] != expected_role:
        fallback = {
            "admin": "/admin",
            "teacher": "/teacher",
            "news_editor": "/news-editor",
            "student": "/curriculum",
        }.get(user["role"], "/")
        return RedirectResponse(url=fallback, status_code=303)
    return None


def render_context(request: Request, **extra: Any) -> dict[str, Any]:
    user = get_session_user(request)
    return {
        "request": request,
        "logged_in": bool(user),
        "user_email": user["email"] if user else None,
        "user_name": user["full_name"] if user else None,
        "user_role": user["role"] if user else None,
        "current_semester": user["current_semester"] if user else None,
        "profession_name": user["profession_name"] if user else "Academic Portal",
        **extra,
    }


def parse_week_map_text(raw_text: str) -> list[dict[str, Any]]:
    if not raw_text.strip():
        return []
    parsed = json.loads(raw_text)
    return parsed if isinstance(parsed, list) else []


def parse_study_library_text(raw_text: str) -> list[dict[str, Any]]:
    if not raw_text.strip():
        return []
    parsed = json.loads(raw_text)
    if not isinstance(parsed, list):
        return []

    normalized = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        videos = []
        for video in item.get("videos", []):
            if not isinstance(video, dict):
                continue
            search_query = (video.get("search_query") or item.get("topic") or "").strip()
            url = (video.get("url") or "").strip()
            if not url and search_query:
                url = f"https://www.youtube.com/results?search_query={quote(search_query)}"
            videos.append(
                {
                    "title": (video.get("title") or "Recommended video").strip(),
                    "reason": (video.get("reason") or "Relevant to the published week topic.").strip(),
                    "search_query": search_query,
                    "url": url,
                }
            )
        normalized.append(
            {
                "week": item.get("week"),
                "topic": (item.get("topic") or "Untitled topic").strip(),
                "videos": videos,
            }
        )
    return normalized


def course_with_content(course: dict[str, Any], content: dict[str, Any] | None) -> dict[str, Any]:
    item = dict(course)
    content = content or {}
    has_content = bool(
        content.get("overview")
        or content.get("week_map")
        or content.get("study_library")
        or content.get("syllabus_text")
    )
    item["overview"] = content.get("overview") or "No course content has been published yet."
    item["weeks"] = content.get("week_map") or []
    teacher = get_user_by_id(content["teacher_user_id"]) if content.get("teacher_user_id") else None
    item["instructors"] = [teacher["full_name"]] if teacher else ["Teacher content pending"]
    item["task_patterns"] = (
        ["Based on the published syllabus and weekly plan"]
        if has_content
        else ["Task and assessment details will appear after the teacher publishes course content."]
    )
    item["professor_notes"] = (
        ["The assistant is using the teacher-published course content."]
        if has_content
        else ["The teacher has not published the syllabus-based details yet."]
    )
    return item


def build_student_library(current_semester: int, semesters: list[dict[str, Any]]) -> list[dict[str, Any]]:
    target_semester = next((semester for semester in semesters if semester["number"] == current_semester), None)
    if not target_semester:
        return []

    library = []
    for course in target_semester.get("courses", []):
        if is_placeholder_course(course):
            continue
        content = get_course_content(course["id"])
        entries = content.get("study_library", []) if content else []
        if not entries:
            continue
        library.append(
            {
                "id": course["id"],
                "name": course["name"],
                "semester_number": current_semester,
                "code": course["code"],
                "entries": entries,
            }
        )
    return library


def discover_rules_documents() -> list[str]:
    configured_dir = os.getenv("RULES_DOCS_DIR")
    candidates = []
    if configured_dir:
        candidates.append(Path(configured_dir))
    if DEFAULT_RULES_DIR.exists():
        candidates.append(DEFAULT_RULES_DIR)
    local_dir = DATA_DIR / "rules_docs"
    if local_dir.exists():
        candidates.append(local_dir)
    local_pdf = DATA_DIR / "rules.pdf"
    if local_pdf.exists() and local_pdf.stat().st_size > 0:
        candidates.append(local_pdf)

    pdfs: list[str] = []
    for candidate in candidates:
        if candidate.is_dir():
            pdfs.extend(str(path) for path in sorted(candidate.glob("*.pdf")))
        elif candidate.suffix.lower() == ".pdf" and candidate.exists():
            pdfs.append(str(candidate))

    unique_pdfs = []
    seen = set()
    for item in pdfs:
        if item not in seen:
            unique_pdfs.append(item)
            seen.add(item)
    return unique_pdfs


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    catalog = load_curriculum()
    semesters, course_index = build_course_index(catalog)
    app.state.catalog = catalog
    app.state.program = catalog.get("program", {"id": DEFAULT_PROGRAM_ID, "name": "Computer Science"})
    app.state.semesters = semesters
    app.state.course_index = course_index
    app.state.rules_rag = RulesRAG(
        document_paths=discover_rules_documents(),
        cache_path=DATA_DIR / "rules_index.json",
    )
    app.state.rules_rag.ensure_index()
    yield


app = FastAPI(title="SDU Student Portal", lifespan=lifespan)
app.add_middleware(
    SessionMiddleware,
    secret_key=os.getenv("APP_SECRET_KEY", secrets.token_hex(32)),
    same_site="lax",
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    user = get_session_user(request)
    return templates.TemplateResponse(
        request,
        "index.html",
        render_context(
            request,
            page_title="Home",
            news_items=get_news_posts(),
            landing_path=default_landing_for_role(user),
        ),
    )


@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request, next: str = "/curriculum"):
    return templates.TemplateResponse(
        request,
        "auth.html",
        render_context(request, page_title="Login", next_path=next, error=None),
    )


@app.post("/login", response_class=HTMLResponse)
async def login_submit(
    request: Request,
    email: str = Form(...),
    password: str = Form(...),
    next_path: str = Form("/curriculum"),
):
    user = authenticate_user(email.strip().lower(), password)
    if not user:
        return templates.TemplateResponse(
            request,
            "auth.html",
            render_context(request, page_title="Login", next_path=next_path, error="Invalid email or password."),
            status_code=400,
        )

    request.session["user_id"] = user["id"]
    request.session["user_email"] = user["email"]
    request.session["full_name"] = user["full_name"]
    request.session["role"] = user["role"]
    request.session["profession_id"] = user["profession_id"]
    request.session["profession_name"] = request.app.state.program["name"]
    request.session["current_semester"] = user["current_semester"]

    redirect_target = {
        "admin": "/admin",
        "teacher": "/teacher",
        "news_editor": "/news-editor",
        "student": next_path or "/curriculum",
    }
    return RedirectResponse(url=redirect_target.get(user["role"], "/"), status_code=303)


@app.get("/logout")
async def logout(request: Request):
    request.session.clear()
    return RedirectResponse(url="/", status_code=303)


@app.get("/admin", response_class=HTMLResponse)
async def admin_page(request: Request):
    redirect = role_required(request, "admin", "/admin")
    if redirect:
        return redirect
    return templates.TemplateResponse(
        request,
        "admin.html",
        render_context(
            request,
            page_title="Admin Panel",
            profession_name="SITAM",
            students=list_users_by_role("student"),
            teachers=list_users_by_role("teacher"),
            news_editors=list_users_by_role("news_editor"),
            course_options=sorted(
                [item for item in request.app.state.course_index.values() if not is_placeholder_course(item)],
                key=lambda item: (item["semester_number"], item["code"]),
            ),
            assignments=get_all_teacher_assignments(request.app.state.course_index),
            admin_email=ADMIN_EMAIL,
            error=None,
            semester_options=list(range(1, 9)),
        ),
    )


@app.post("/admin/users")
async def create_user_route(
    request: Request,
    full_name: str = Form(...),
    email: str = Form(...),
    password: str = Form(...),
    role: str = Form(...),
    current_semester: int = Form(1),
):
    redirect = role_required(request, "admin", "/admin")
    if redirect:
        return redirect

    role = role.strip()
    valid_roles = {"student", "teacher", "news_editor"}
    if role not in valid_roles:
        error = "Unsupported role."
    elif not full_name.strip():
        error = "Full name is required."
    elif "@" not in email:
        error = "Enter a valid email."
    elif len(password) < 6:
        error = "Password must contain at least 6 characters."
    else:
        error = create_portal_user(full_name, email, password, role, current_semester)

    if error:
        return templates.TemplateResponse(
            request,
            "admin.html",
            render_context(
                request,
                page_title="Admin Panel",
                profession_name="SITAM",
                students=list_users_by_role("student"),
                teachers=list_users_by_role("teacher"),
                news_editors=list_users_by_role("news_editor"),
                course_options=sorted(
                    [item for item in request.app.state.course_index.values() if not is_placeholder_course(item)],
                    key=lambda item: (item["semester_number"], item["code"]),
                ),
                assignments=get_all_teacher_assignments(request.app.state.course_index),
                admin_email=ADMIN_EMAIL,
                error=error,
                semester_options=list(range(1, 9)),
            ),
            status_code=400,
        )
    return RedirectResponse(url="/admin", status_code=303)


@app.post("/admin/teacher-courses")
async def assign_course_route(
    request: Request,
    teacher_user_id: int = Form(...),
    course_id: str = Form(...),
):
    redirect = role_required(request, "admin", "/admin")
    if redirect:
        return redirect
    error = assign_teacher_course(teacher_user_id, course_id)
    if error:
        return templates.TemplateResponse(
            request,
            "admin.html",
            render_context(
                request,
                page_title="Admin Panel",
                profession_name="SITAM",
                students=list_users_by_role("student"),
                teachers=list_users_by_role("teacher"),
                news_editors=list_users_by_role("news_editor"),
                course_options=sorted(
                    [item for item in request.app.state.course_index.values() if not is_placeholder_course(item)],
                    key=lambda item: (item["semester_number"], item["code"]),
                ),
                assignments=get_all_teacher_assignments(request.app.state.course_index),
                admin_email=ADMIN_EMAIL,
                error=error,
                semester_options=list(range(1, 9)),
            ),
            status_code=400,
        )
    return RedirectResponse(url="/admin", status_code=303)


@app.post("/admin/delete-user")
async def delete_user_route(
    request: Request,
    user_id: int = Form(...),
):
    redirect = role_required(request, "admin", "/admin")
    if redirect:
        return redirect
    error = delete_portal_user(user_id)
    if error:
        return templates.TemplateResponse(
            request,
            "admin.html",
            render_context(
                request,
                page_title="Admin Panel",
                profession_name="SITAM",
                students=list_users_by_role("student"),
                teachers=list_users_by_role("teacher"),
                news_editors=list_users_by_role("news_editor"),
                course_options=sorted(
                    [item for item in request.app.state.course_index.values() if not is_placeholder_course(item)],
                    key=lambda item: (item["semester_number"], item["code"]),
                ),
                assignments=get_all_teacher_assignments(request.app.state.course_index),
                admin_email=ADMIN_EMAIL,
                error=error,
                semester_options=list(range(1, 9)),
            ),
            status_code=400,
        )
    return RedirectResponse(url="/admin", status_code=303)


@app.post("/admin/remove-assignment")
async def remove_assignment_route(
    request: Request,
    assignment_id: int = Form(...),
):
    redirect = role_required(request, "admin", "/admin")
    if redirect:
        return redirect
    error = remove_teacher_assignment(assignment_id)
    if error:
        return templates.TemplateResponse(
            request,
            "admin.html",
            render_context(
                request,
                page_title="Admin Panel",
                profession_name="SITAM",
                students=list_users_by_role("student"),
                teachers=list_users_by_role("teacher"),
                news_editors=list_users_by_role("news_editor"),
                course_options=sorted(
                    [item for item in request.app.state.course_index.values() if not is_placeholder_course(item)],
                    key=lambda item: (item["semester_number"], item["code"]),
                ),
                assignments=get_all_teacher_assignments(request.app.state.course_index),
                admin_email=ADMIN_EMAIL,
                error=error,
                semester_options=list(range(1, 9)),
            ),
            status_code=400,
        )
    return RedirectResponse(url="/admin", status_code=303)


@app.post("/admin/reset-password")
async def reset_password_route(
    request: Request,
    user_id: int = Form(...),
    new_password: str = Form(...),
):
    redirect = role_required(request, "admin", "/admin")
    if redirect:
        return redirect
    error = reset_user_password(user_id, new_password)
    if error:
        return templates.TemplateResponse(
            request,
            "admin.html",
            render_context(
                request,
                page_title="Admin Panel",
                profession_name="SITAM",
                students=list_users_by_role("student"),
                teachers=list_users_by_role("teacher"),
                news_editors=list_users_by_role("news_editor"),
                course_options=sorted(
                    [item for item in request.app.state.course_index.values() if not is_placeholder_course(item)],
                    key=lambda item: (item["semester_number"], item["code"]),
                ),
                assignments=get_all_teacher_assignments(request.app.state.course_index),
                admin_email=ADMIN_EMAIL,
                error=error,
                semester_options=list(range(1, 9)),
            ),
            status_code=400,
        )
    return RedirectResponse(url="/admin", status_code=303)


@app.post("/admin/advance-semester")
async def advance_students_route(request: Request):
    redirect = role_required(request, "admin", "/admin")
    if redirect:
        return redirect
    advance_all_students()
    return RedirectResponse(url="/admin", status_code=303)


@app.get("/teacher", response_class=HTMLResponse)
async def teacher_dashboard(request: Request):
    redirect = role_required(request, "teacher", "/teacher")
    if redirect:
        return redirect
    user = get_session_user(request)
    courses = build_teacher_course_cards(user["id"], request.app.state.course_index)
    return templates.TemplateResponse(
        request,
        "teacher.html",
        render_context(request, page_title="Teacher Panel", courses=courses),
    )


@app.get("/teacher/course/{course_id}", response_class=HTMLResponse)
async def teacher_course_editor(request: Request, course_id: str):
    redirect = role_required(request, "teacher", f"/teacher/course/{course_id}")
    if redirect:
        return redirect

    user = get_session_user(request)
    allowed_courses = set(get_teacher_courses(user["id"]))
    if course_id not in allowed_courses:
        return RedirectResponse(url="/teacher", status_code=303)

    course = request.app.state.course_index.get(course_id)
    if not course:
        return RedirectResponse(url="/teacher", status_code=303)

    content = get_course_content(course_id) or {}
    return templates.TemplateResponse(
        request,
        "teacher_course.html",
        render_context(
            request,
            page_title=course["name"],
            course=course,
            content=content,
            week_map=content.get("week_map", []),
            study_library=content.get("study_library", []),
            week_map_text=json.dumps(content.get("week_map", []), ensure_ascii=False, indent=2),
            study_library_text=json.dumps(content.get("study_library", []), ensure_ascii=False, indent=2),
            message=None,
            error=None,
        ),
    )


@app.post("/teacher/course/{course_id}/clear")
async def teacher_clear_course_content(request: Request, course_id: str):
    redirect = role_required(request, "teacher", f"/teacher/course/{course_id}")
    if redirect:
        return redirect

    user = get_session_user(request)
    allowed_courses = set(get_teacher_courses(user["id"]))
    if course_id not in allowed_courses:
        return RedirectResponse(url="/teacher", status_code=303)

    existing = get_course_content(course_id) or {}
    save_course_content(
        course_id=course_id,
        teacher_user_id=user["id"],
        syllabus_filename=existing.get("syllabus_filename", ""),
        syllabus_path=existing.get("syllabus_path", ""),
        syllabus_text=existing.get("syllabus_text", ""),
        overview="",
        week_map=[],
        study_library=[],
    )
    return RedirectResponse(url=f"/teacher/course/{course_id}", status_code=303)


@app.post("/teacher/course/{course_id}/upload")
async def teacher_upload_syllabus(request: Request, course_id: str, syllabus_file: UploadFile = File(...)):
    redirect = role_required(request, "teacher", f"/teacher/course/{course_id}")
    if redirect:
        return redirect

    user = get_session_user(request)
    allowed_courses = set(get_teacher_courses(user["id"]))
    if course_id not in allowed_courses:
        return RedirectResponse(url="/teacher", status_code=303)

    course = request.app.state.course_index.get(course_id)
    if not course:
        return RedirectResponse(url="/teacher", status_code=303)

    suffix = Path(syllabus_file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_SYLLABUS_EXTENSIONS:
        content = get_course_content(course_id) or {}
        return templates.TemplateResponse(
            request,
            "teacher_course.html",
            render_context(
                request,
                page_title=course["name"],
                course=course,
                content=content,
                week_map=content.get("week_map", []),
                study_library=content.get("study_library", []),
                week_map_text=json.dumps(content.get("week_map", []), ensure_ascii=False, indent=2),
                study_library_text=json.dumps(content.get("study_library", []), ensure_ascii=False, indent=2),
                message=None,
                error="Upload a PDF or DOCX syllabus.",
            ),
            status_code=400,
        )

    file_bytes = await syllabus_file.read()
    safe_name = sanitize_filename(syllabus_file.filename or f"{course_id}{suffix}")
    target = syllabus_upload_dir(course_id) / safe_name
    target.write_bytes(file_bytes)
    syllabus_text = extract_syllabus_text(target)

    existing = get_course_content(course_id) or {}
    save_course_content(
        course_id=course_id,
        teacher_user_id=user["id"],
        syllabus_filename=safe_name,
        syllabus_path=str(target),
        syllabus_text=syllabus_text,
        overview=existing.get("overview", ""),
        week_map=existing.get("week_map", []),
        study_library=existing.get("study_library", []),
    )
    return RedirectResponse(url=f"/teacher/course/{course_id}", status_code=303)


@app.post("/teacher/course/{course_id}/generate")
async def teacher_generate_draft(request: Request, course_id: str):
    redirect = role_required(request, "teacher", f"/teacher/course/{course_id}")
    if redirect:
        return redirect

    user = get_session_user(request)
    allowed_courses = set(get_teacher_courses(user["id"]))
    if course_id not in allowed_courses:
        return RedirectResponse(url="/teacher", status_code=303)

    course = request.app.state.course_index.get(course_id)
    content = get_course_content(course_id)
    if not course:
        return RedirectResponse(url="/teacher", status_code=303)
    if not content or not content.get("syllabus_text"):
        return templates.TemplateResponse(
            request,
            "teacher_course.html",
            render_context(
                request,
                page_title=course["name"],
                course=course,
                content=content or {},
                week_map=(content or {}).get("week_map", []),
                study_library=(content or {}).get("study_library", []),
                week_map_text=json.dumps((content or {}).get("week_map", []), ensure_ascii=False, indent=2),
                study_library_text=json.dumps((content or {}).get("study_library", []), ensure_ascii=False, indent=2),
                message=None,
                error="Upload a syllabus first so the AI can draft the week map and study library.",
            ),
            status_code=400,
        )

    try:
        draft = generate_course_content_from_syllabus(content["syllabus_text"], course)
    except GroqConfigurationError as exc:
        return templates.TemplateResponse(
            request,
            "teacher_course.html",
            render_context(
                request,
                page_title=course["name"],
                course=course,
                content=content,
                week_map=content.get("week_map", []),
                study_library=content.get("study_library", []),
                week_map_text=json.dumps(content.get("week_map", []), ensure_ascii=False, indent=2),
                study_library_text=json.dumps(content.get("study_library", []), ensure_ascii=False, indent=2),
                message=None,
                error=str(exc),
            ),
            status_code=500,
        )
    except Exception:
        return templates.TemplateResponse(
            request,
            "teacher_course.html",
            render_context(
                request,
                page_title=course["name"],
                course=course,
                content=content,
                week_map=content.get("week_map", []),
                study_library=content.get("study_library", []),
                week_map_text=json.dumps(content.get("week_map", []), ensure_ascii=False, indent=2),
                study_library_text=json.dumps(content.get("study_library", []), ensure_ascii=False, indent=2),
                message=None,
                error="AI draft could not be generated from the remote model right now. Try again, or continue with manual editing.",
            ),
            status_code=500,
        )

    save_course_content(
        course_id=course_id,
        teacher_user_id=user["id"],
        syllabus_filename=content.get("syllabus_filename", ""),
        syllabus_path=content.get("syllabus_path", ""),
        syllabus_text=content.get("syllabus_text", ""),
        overview=draft.get("overview", ""),
        week_map=draft.get("week_map", []),
        study_library=draft.get("study_library", []),
    )
    return RedirectResponse(url=f"/teacher/course/{course_id}", status_code=303)


@app.post("/teacher/course/{course_id}/save")
async def teacher_save_manual(
    request: Request,
    course_id: str,
    overview: str = Form(""),
    week_map_text: str = Form("[]"),
    study_library_text: str = Form("[]"),
):
    redirect = role_required(request, "teacher", f"/teacher/course/{course_id}")
    if redirect:
        return redirect

    user = get_session_user(request)
    allowed_courses = set(get_teacher_courses(user["id"]))
    if course_id not in allowed_courses:
        return RedirectResponse(url="/teacher", status_code=303)

    course = request.app.state.course_index.get(course_id)
    existing = get_course_content(course_id) or {}
    if not course:
        return RedirectResponse(url="/teacher", status_code=303)

    try:
        week_map = parse_week_map_text(week_map_text)
        study_library = parse_study_library_text(study_library_text)
    except json.JSONDecodeError as exc:
        return templates.TemplateResponse(
            request,
            "teacher_course.html",
            render_context(
                request,
                page_title=course["name"],
                course=course,
                content=existing,
                week_map=existing.get("week_map", []),
                study_library=existing.get("study_library", []),
                week_map_text=week_map_text,
                study_library_text=study_library_text,
                message=None,
                error=f"JSON format error: {exc}",
            ),
            status_code=400,
        )

    save_course_content(
        course_id=course_id,
        teacher_user_id=user["id"],
        syllabus_filename=existing.get("syllabus_filename", ""),
        syllabus_path=existing.get("syllabus_path", ""),
        syllabus_text=existing.get("syllabus_text", ""),
        overview=overview,
        week_map=week_map,
        study_library=study_library,
    )
    return RedirectResponse(url=f"/teacher/course/{course_id}", status_code=303)


@app.get("/news-editor", response_class=HTMLResponse)
async def news_editor_dashboard(request: Request):
    redirect = role_required(request, "news_editor", "/news-editor")
    if redirect:
        return redirect
    return templates.TemplateResponse(
        request,
        "news_editor.html",
        render_context(request, page_title="News Editor", news_items=get_news_posts(), error=None),
    )


@app.post("/news-editor/delete-post")
async def delete_news_post_route(
    request: Request,
    post_id: int = Form(...),
):
    redirect = role_required(request, "news_editor", "/news-editor")
    if redirect:
        return redirect
    user = get_session_user(request)
    error = delete_news_post(post_id, user["role"], user["id"])
    if error:
        return templates.TemplateResponse(
            request,
            "news_editor.html",
            render_context(request, page_title="News Editor", news_items=get_news_posts(), error=error),
            status_code=400,
        )
    return RedirectResponse(url="/news-editor", status_code=303)


@app.post("/news-editor/posts")
async def create_news_post_route(
    request: Request,
    title: str = Form(...),
    summary: str = Form(...),
    tag: str = Form("Campus"),
    body: str = Form(""),
):
    redirect = role_required(request, "news_editor", "/news-editor")
    if redirect:
        return redirect
    user = get_session_user(request)
    if not title.strip() or not summary.strip():
        return templates.TemplateResponse(
            request,
            "news_editor.html",
            render_context(request, page_title="News Editor", news_items=get_news_posts(), error="Title and summary are required."),
            status_code=400,
        )
    save_news_post(title, summary, tag, body, user["id"])
    return RedirectResponse(url="/news-editor", status_code=303)


@app.get("/curriculum", response_class=HTMLResponse)
async def curriculum_page(request: Request):
    redirect = role_required(request, "student", "/curriculum")
    if redirect:
        return redirect

    user = get_session_user(request)
    semester = next((item for item in request.app.state.semesters if item["number"] == user["current_semester"]), None)
    if not semester:
        return RedirectResponse(url="/", status_code=303)

    semester_view = dict(semester)
    courses_view = []
    for course in semester["courses"]:
        item = dict(course)
        content = get_course_content(course["id"])
        syllabus_path = Path(content["syllabus_path"]) if content and content.get("syllabus_path") else None
        item["syllabus_url"] = (
            f"/materials/{course['id']}"
            if syllabus_path and syllabus_path.exists()
            else ""
        )
        courses_view.append(item)
    semester_view["courses"] = courses_view

    return templates.TemplateResponse(
        request,
        "curriculum.html",
        render_context(
            request,
            page_title="Curriculum",
            semester=semester_view,
            program=request.app.state.program,
        ),
    )


@app.get("/assistant", response_class=HTMLResponse)
async def assistant_root(request: Request):
    redirect = role_required(request, "student", "/assistant")
    if redirect:
        return redirect
    user = get_session_user(request)
    semester = next((item for item in request.app.state.semesters if item["number"] == user["current_semester"]), None)
    if not semester:
        return RedirectResponse(url="/curriculum", status_code=303)
    first_course = next((course["id"] for course in semester["courses"] if not is_placeholder_course(course)), None)
    if not first_course:
        return RedirectResponse(url="/curriculum", status_code=303)
    return RedirectResponse(url=f"/assistant/{first_course}", status_code=303)


@app.get("/assistant/{course_id}", response_class=HTMLResponse)
async def assistant_page(request: Request, course_id: str):
    redirect = role_required(request, "student", f"/assistant/{course_id}")
    if redirect:
        return redirect

    user = get_session_user(request)
    course = request.app.state.course_index.get(course_id)
    if not course or course["semester_number"] != user["current_semester"] or is_placeholder_course(course):
        return RedirectResponse(url="/curriculum", status_code=303)

    content = get_course_content(course_id)
    semester_courses = [
        course_with_content(item, get_course_content(item["id"]))
        for item in request.app.state.semesters[user["current_semester"] - 1]["courses"]
        if not is_placeholder_course(item)
    ]
    subject = course_with_content(course, content)

    return templates.TemplateResponse(
        request,
        "assistant.html",
        render_context(
            request,
            page_title=course["name"],
            subject=subject,
            semester_subjects=semester_courses,
        ),
    )


@app.get("/videos", response_class=HTMLResponse)
async def study_library_page(request: Request, search: str = ""):
    redirect = role_required(request, "student", "/videos")
    if redirect:
        return redirect
    user = get_session_user(request)
    library = build_student_library(user["current_semester"], request.app.state.semesters)
    query = search.strip().lower()
    if query:
        library = [item for item in library if query in item["name"].lower() or query in item["code"].lower()]
    return templates.TemplateResponse(
        request,
        "videos.html",
        render_context(
            request,
            page_title="Study Library",
            library=library,
            search=search,
            semester_number=user["current_semester"],
        ),
    )


@app.get("/rules", response_class=HTMLResponse)
async def rules_page(request: Request):
    redirect = login_required(request, "/rules")
    if redirect:
        return redirect
    rag: RulesRAG = request.app.state.rules_rag
    return templates.TemplateResponse(
        request,
        "rules.html",
        render_context(
            request,
            page_title="Rules & Regulations",
            doc_count=rag.document_count,
            chunk_count=rag.chunk_count,
        ),
    )


@app.get("/materials/{course_id}")
async def download_syllabus(request: Request, course_id: str):
    redirect = login_required(request, f"/materials/{course_id}")
    if redirect:
        return JSONResponse({"error": "Authentication required."}, status_code=401)
    content = get_course_content(course_id)
    if not content or not content.get("syllabus_path"):
        return templates.TemplateResponse(
            request,
            "material_unavailable.html",
            render_context(
                request,
                page_title="Material",
                message="Material is not ready yet.",
            ),
            status_code=404,
        )
    target = Path(content["syllabus_path"])
    if not target.exists():
        return templates.TemplateResponse(
            request,
            "material_unavailable.html",
            render_context(
                request,
                page_title="Material",
                message="Material is not ready yet.",
            ),
            status_code=404,
        )
    return FileResponse(path=target, filename=content.get("syllabus_filename") or target.name)


@app.post("/api/chat/assistant")
async def api_chat_assistant(request: Request, payload: ChatRequest):
    redirect = role_required(request, "student", "/curriculum")
    if redirect:
        return JSONResponse({"error": "Authentication required."}, status_code=401)

    user = get_session_user(request)
    course = request.app.state.course_index.get(payload.subject_id or "")
    if not course or course["semester_number"] != user["current_semester"] or is_placeholder_course(course):
        return JSONResponse({"error": "Subject not available for this student."}, status_code=404)

    subject = course_with_content(course, get_course_content(course["id"]))
    try:
        reply = ask_assistant(payload.message, subject)
        return {"reply": reply}
    except GroqConfigurationError as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)
    except Exception as exc:  # pragma: no cover
        return JSONResponse({"error": f"Assistant error: {exc}"}, status_code=500)


@app.post("/api/chat/rules")
async def api_chat_rules(request: Request, payload: ChatRequest):
    redirect = login_required(request, "/rules")
    if redirect:
        return JSONResponse({"error": "Authentication required."}, status_code=401)

    rag: RulesRAG = request.app.state.rules_rag
    try:
        result = ask_rules(payload.message, rag)
        return result
    except GroqConfigurationError as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)
    except Exception as exc:  # pragma: no cover
        return JSONResponse({"error": f"Rules assistant error: {exc}"}, status_code=500)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
