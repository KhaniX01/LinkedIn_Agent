"""LinkedIn Post Agent - generate, format and publish LinkedIn posts.

Stack: Streamlit + Groq (openai/gpt-oss-120b) + LinkedIn OAuth 2.0 / REST API.
All credentials come from st.secrets (or environment variables) only.
"""

import hashlib
import hmac
import inspect
import os
import re
import time
from urllib.parse import quote, urlencode

import requests
import streamlit as st
from groq import Groq

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
APP_TITLE = "LinkedIn Post Agent"
GROQ_MODEL = "openai/gpt-oss-120b"
LINKEDIN_VERSION = "202606"
SCOPES = "openid profile w_member_social"

AUTH_URL = "https://www.linkedin.com/oauth/v2/authorization"
TOKEN_URL = "https://www.linkedin.com/oauth/v2/accessToken"
USERINFO_URL = "https://api.linkedin.com/v2/userinfo"
POSTS_URL = "https://api.linkedin.com/rest/posts"
IMAGES_URL = "https://api.linkedin.com/rest/images"
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB guard for uploads

POST_HARD_LIMIT = 3000   # LinkedIn commentary limit
CHUNK_LIMIT = 2950       # max size of each chunk we publish
LABEL_RESERVE = 16       # room for "\n\n(99/99)" incl. escaping
REQUEST_TIMEOUT = 30

st.set_page_config(page_title=APP_TITLE, page_icon="💼", layout="centered")


# --------------------------------------------------------------------------
# Secrets (never shown to end users)
# --------------------------------------------------------------------------
def _clean(value) -> str:
    """Keep only ASCII, non-whitespace characters (prevents httpx header crashes)."""
    return "".join(ch for ch in str(value) if ord(ch) < 128 and not ch.isspace())


def get_secret(name: str) -> str:
    value = None
    try:
        value = st.secrets.get(name)
    except Exception:
        value = None
    if not value:
        value = os.environ.get(name)
    return _clean(value) if value else ""


CFG = {
    key: get_secret(key)
    for key in (
        "GROQ_API_KEY",
        "LINKEDIN_CLIENT_ID",
        "LINKEDIN_CLIENT_SECRET",
        "LINKEDIN_REDIRECT_URI",
    )
}
_missing = [k for k, v in CFG.items() if not v]
if _missing:
    st.title(f"💼 {APP_TITLE}")
    st.error(
        "This app is not configured yet. The administrator must add these "
        "secrets: " + ", ".join(_missing)
    )
    st.stop()


def _wide(fn) -> dict:
    """Full-width kwargs that work on old and new Streamlit versions."""
    params = inspect.signature(fn).parameters
    return {"width": "stretch"} if "width" in params else {"use_container_width": True}


# --------------------------------------------------------------------------
# LinkedIn native formatting engine
# --------------------------------------------------------------------------
def _shift(text: str, upper: int, lower: int, digit=None) -> str:
    out = []
    for ch in text:
        if "A" <= ch <= "Z":
            out.append(chr(upper + ord(ch) - 65))
        elif "a" <= ch <= "z":
            out.append(chr(lower + ord(ch) - 97))
        elif digit is not None and "0" <= ch <= "9":
            out.append(chr(digit + ord(ch) - 48))
        else:
            out.append(ch)
    return "".join(out)


def to_bold(text: str) -> str:
    return _shift(text, 0x1D5D4, 0x1D5EE, 0x1D7EC)


def to_italic(text: str) -> str:
    return _shift(text, 0x1D608, 0x1D622)


def to_bold_italic(text: str) -> str:
    return _shift(text, 0x1D63C, 0x1D656, 0x1D7EC)


_URL_RE = re.compile(r"https?://[^\s<>()\[\]]+")


def format_for_linkedin(text: str) -> str:
    """Convert Markdown-ish text into LinkedIn-friendly Unicode text."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Code fences, horizontal rules, inline code ticks.
    text = re.sub(r"^[ \t]*```.*$", "", text, flags=re.M)
    text = re.sub(r"^[ \t]*([-*_])(?:[ \t]*\1){2,}[ \t]*$", "", text, flags=re.M)
    text = re.sub(r"`([^`\n]+)`", r"\1", text)

    # Protect URLs (so https:// is never treated as //highlight//).
    urls = []

    def _stash(match):
        urls.append(match.group(0))
        return chr(0xE100 + len(urls) - 1)

    text = _URL_RE.sub(_stash, text)

    # Headings -> bold (a space after '#' is required, so #hashtags are safe).
    def _heading(match):
        inner = re.sub(r"\*{1,3}|__", "", match.group(1))
        return to_bold(inner)

    text = re.sub(r"^[ \t]*#{1,6}[ \t]+(.+?)[ \t]*$", _heading, text, flags=re.M)

    # Bullets: "- item" / "* item" / "+ item" -> "• item".
    text = re.sub(r"^([ \t]*)[-*+][ \t]+", r"\1• ", text, flags=re.M)

    # Bold-italic, bold, highlight, italic.
    text = re.sub(r"\*\*\*(?!\s)(.+?)(?<!\s)\*\*\*", lambda m: to_bold_italic(m.group(1)), text)
    text = re.sub(r"\*\*(?!\s)(.+?)(?<!\s)\*\*", lambda m: to_bold(m.group(1)), text)
    text = re.sub(r"__(?!\s)(.+?)(?<!\s)__", lambda m: to_bold(m.group(1)), text)
    text = re.sub(r"//(?!\s)(.+?)(?<!\s)//", lambda m: to_bold(m.group(1)), text)
    text = re.sub(
        r"(?<![\w*])\*(?!\s)([^*\n]+?)(?<!\s)\*(?![\w*])",
        lambda m: to_italic(m.group(1)),
        text,
    )
    text = re.sub(
        r"(?<!\w)_(?!\s)([^_\n]+?)(?<!\s)_(?!\w)",
        lambda m: to_italic(m.group(1)),
        text,
    )

    # Restore URLs.
    def _restore(match):
        idx = ord(match.group(0)) - 0xE100
        return urls[idx] if 0 <= idx < len(urls) else match.group(0)

    text = re.sub(r"[\uE100-\uF8FF]", _restore, text)

    text = re.sub(r"[ \t]+$", "", text, flags=re.M)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# --------------------------------------------------------------------------
# Length handling & chunking
# --------------------------------------------------------------------------
_RESERVED = re.compile(r"([\\|{}@\[\]()<>*_~])")


def escape_commentary(text: str) -> str:
    """LinkedIn's commentary uses 'little text' format: reserved characters
    must be backslash-escaped or the post is silently truncated.
    '#' is left alone so hashtags keep working."""
    return _RESERVED.sub(r"\\\1", text)


def li_len(text: str) -> int:
    """Length as LinkedIn would count the payload (escaped, UTF-16 units)."""
    return len(escape_commentary(text).encode("utf-16-le")) // 2


def _split_text(text: str, limit: int, level: int = 0) -> list:
    if li_len(text) <= limit:
        return [text]
    if level == 0:
        parts, sep = re.split(r"\n\s*\n", text), "\n\n"
    elif level == 1:
        parts, sep = text.split("\n"), "\n"
    elif level == 2:
        parts, sep = re.split(r"(?<=[.!?])\s+", text), " "
    elif level == 3:
        parts, sep = text.split(" "), " "
    else:
        step = max(1, limit // 4)
        return [text[i:i + step] for i in range(0, len(text), step)]

    chunks, current = [], ""
    for part in parts:
        if li_len(part) > limit:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split_text(part, limit, level + 1))
            continue
        candidate = f"{current}{sep}{part}" if current else part
        if li_len(candidate) <= limit:
            current = candidate
        else:
            chunks.append(current)
            current = part
    if current:
        chunks.append(current)
    return chunks


def split_into_linkedin_chunks(text: str, limit: int = CHUNK_LIMIT) -> list:
    """Return one post if it fits under 3,000 chars, else labelled chunks."""
    text = text.strip()
    if not text:
        return []
    if li_len(text) < POST_HARD_LIMIT:
        return [text]
    pieces = [p.strip() for p in _split_text(text, limit - LABEL_RESERVE) if p.strip()]
    total = len(pieces)
    return [f"{piece}\n\n({i}/{total})" for i, piece in enumerate(pieces, 1)]


# --------------------------------------------------------------------------
# LinkedIn OAuth
# --------------------------------------------------------------------------
def make_state() -> str:
    """Stateless, signed CSRF token (session_state is lost on OAuth redirect)."""
    ts = str(int(time.time()))
    sig = hmac.new(CFG["LINKEDIN_CLIENT_SECRET"].encode(), ts.encode(), hashlib.sha256).hexdigest()[:32]
    return f"{ts}.{sig}"


def verify_state(state: str) -> bool:
    try:
        ts, sig = state.split(".", 1)
        age = time.time() - int(ts)
    except Exception:
        return False
    expected = hmac.new(CFG["LINKEDIN_CLIENT_SECRET"].encode(), ts.encode(), hashlib.sha256).hexdigest()[:32]
    return hmac.compare_digest(sig, expected) and 0 <= age <= 1800


def build_auth_url() -> str:
    params = {
        "response_type": "code",
        "client_id": CFG["LINKEDIN_CLIENT_ID"],
        "redirect_uri": CFG["LINKEDIN_REDIRECT_URI"],
        "state": make_state(),
        "scope": SCOPES,
    }
    return f"{AUTH_URL}?{urlencode(params, quote_via=quote)}"


def exchange_code(code: str) -> str:
    try:
        resp = requests.post(
            TOKEN_URL,
            data={
                "grant_type": "authorization_code",
                "code": code,
                "client_id": CFG["LINKEDIN_CLIENT_ID"],
                "client_secret": CFG["LINKEDIN_CLIENT_SECRET"],
                "redirect_uri": CFG["LINKEDIN_REDIRECT_URI"],
            },
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"Token exchange network error: {exc}") from exc
    if resp.status_code != 200:
        raise RuntimeError(f"Token exchange failed - HTTP {resp.status_code}\n{resp.text}")
    token = resp.json().get("access_token")
    if not token:
        raise RuntimeError(f"No access_token in response: {resp.text}")
    return _clean(token)


def fetch_userinfo(token: str) -> dict:
    try:
        resp = requests.get(
            USERINFO_URL,
            headers={"Authorization": f"Bearer {token}"},
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"Userinfo network error: {exc}") from exc
    if resp.status_code != 200:
        raise RuntimeError(f"Userinfo failed - HTTP {resp.status_code}\n{resp.text}")
    info = resp.json()
    sub = info.get("sub")
    if not sub:
        raise RuntimeError(f"No 'sub' in userinfo response: {resp.text}")
    name = info.get("name") or f"{info.get('given_name', '')} {info.get('family_name', '')}".strip() or "LinkedIn user"
    return {"urn": f"urn:li:person:{sub}", "name": name}


def handle_oauth_callback() -> None:
    qp = st.query_params
    if "code" not in qp and "error" not in qp:
        return
    code = qp.get("code", "")
    error = qp.get("error", "")
    desc = qp.get("error_description", "")
    state = qp.get("state", "")
    st.query_params.clear()

    if error:
        st.session_state["auth_error"] = f"LinkedIn returned an error: {error} {desc}".strip()
    elif not verify_state(state):
        st.session_state["auth_error"] = "Security check failed (invalid or expired state). Please click Connect again."
    else:
        try:
            token = exchange_code(code)
            info = fetch_userinfo(token)
            st.session_state["li_token"] = token
            st.session_state["li_urn"] = info["urn"]
            st.session_state["li_name"] = info["name"]
            st.session_state.pop("auth_error", None)
        except RuntimeError as exc:
            st.session_state["auth_error"] = str(exc)
    st.rerun()


# --------------------------------------------------------------------------
# Groq generation
# --------------------------------------------------------------------------
SYSTEM_PROMPT = """You are an expert LinkedIn SEO strategist and inbound lead-generation copywriter.

Write ONE LinkedIn post about the user's topic.

Rules:
- Start with a strong 2-line hook that contains the main keyword and creates curiosity. Keep each hook line short.
- Then give scannable, practical insights: short paragraphs (1-2 lines), blank line between them, and a few bullet points starting with "- ".
- Use real, specific, actionable advice. No fluff, no buzzword soup, no invented statistics.
- You may use **bold** for a few key phrases. Do not use headings, tables, code blocks or emojis overload (max 3 emojis).
- End with a low-friction call to action inviting people to comment or send a DM (e.g. ask a simple question).
- Finish with 3 to 5 relevant hashtags on the last line.
- Aim for about 1,200 to 2,200 characters.
- Output ONLY the post text. No preamble, no explanations, no surrounding quotes."""


def generate_post(topic: str) -> str:
    client = Groq(api_key=CFG["GROQ_API_KEY"])
    resp = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Topic: {topic}"},
        ],
        temperature=0.7,
        max_completion_tokens=4096,
    )
    return (resp.choices[0].message.content or "").strip()


# --------------------------------------------------------------------------
# LinkedIn publishing
# --------------------------------------------------------------------------
def upload_image(token: str, owner_urn: str, data: bytes, content_type: str = "") -> str:
    """Two-step LinkedIn image upload. Returns the image URN (urn:li:image:...)."""
    headers = {
        "Authorization": f"Bearer {token}",
        "Linkedin-Version": LINKEDIN_VERSION,
        "X-Restli-Protocol-Version": "2.0.0",
        "Content-Type": "application/json",
    }
    try:
        init = requests.post(
            f"{IMAGES_URL}?action=initializeUpload",
            headers=headers,
            json={"initializeUploadRequest": {"owner": owner_urn}},
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"Image upload init network error: {exc}") from exc
    if init.status_code not in (200, 201):
        raise RuntimeError(f"Image upload init failed - HTTP {init.status_code}\n{init.text}")

    value = init.json().get("value", {})
    upload_url, image_urn = value.get("uploadUrl"), value.get("image")
    if not upload_url or not image_urn:
        raise RuntimeError(f"Unexpected init response: {init.text}")

    try:
        put = requests.put(
            upload_url,
            data=data,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": content_type or "application/octet-stream",
            },
            timeout=120,
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"Image binary upload network error: {exc}") from exc
    if put.status_code not in (200, 201):
        raise RuntimeError(f"Image binary upload failed - HTTP {put.status_code}\n{put.text}")
    return image_urn


def publish_post(
    token: str,
    author_urn: str,
    text: str,
    image_urn: str = None,
    alt_text: str = "",
) -> requests.Response:
    headers = {
        "Authorization": f"Bearer {token}",
        "Linkedin-Version": LINKEDIN_VERSION,
        "X-Restli-Protocol-Version": "2.0.0",
        "Content-Type": "application/json",
    }
    body = {
        "author": author_urn,
        "commentary": escape_commentary(text),
        "visibility": "PUBLIC",
        "distribution": {
            "feedDistribution": "MAIN_FEED",
            "targetEntities": [],
            "thirdPartyDistributionChannels": [],
        },
        "lifecycleState": "PUBLISHED",
        "isReshareDisabledByAuthor": False,
    }
    if image_urn:
        media = {"id": image_urn}
        if alt_text.strip():
            media["altText"] = alt_text.strip()[:4000]
        body["content"] = {"media": media}
    return requests.post(POSTS_URL, headers=headers, json=body, timeout=REQUEST_TIMEOUT)


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------
handle_oauth_callback()

st.title(f"💼 {APP_TITLE}")

connected = bool(st.session_state.get("li_token"))

# ---- Top connection bar ----
if connected:
    left, right = st.columns([4, 1])
    left.success(f"Connected to LinkedIn as {st.session_state['li_name']}")
    if right.button("Disconnect", **_wide(st.button)):
        for key in ("li_token", "li_urn", "li_name"):
            st.session_state.pop(key, None)
        st.rerun()
else:
    if st.session_state.get("auth_error"):
        st.error("Could not connect to LinkedIn.")
        st.code(st.session_state["auth_error"])
    st.link_button(
        "Connect LinkedIn (Sign in with Google)",
        build_auth_url(),
        type="primary",
        **_wide(st.link_button),
    )
    st.caption("On LinkedIn's login screen, you can choose “Sign in with Google”.")

st.divider()

# ---- Topic input & generation ----
topic = st.text_input("Enter your topic", placeholder="e.g. How AI agents are changing hospital management")

if st.button("Generate LinkedIn Post", type="primary", **_wide(st.button)):
    if not topic.strip():
        st.warning("Please enter a topic first.")
    else:
        with st.spinner("Writing your post..."):
            try:
                raw = generate_post(topic.strip())
                if not raw:
                    st.error("The model returned an empty response. Please try again.")
                else:
                    st.session_state["draft"] = format_for_linkedin(raw)
            except Exception as exc:  # noqa: BLE001 - surface everything for debugging
                status = getattr(exc, "status_code", None)
                st.error(f"Groq request failed{f' - HTTP {status}' if status else ''}")
                st.code(f"{type(exc).__name__}: {exc}")

# ---- Editable draft ----
if "draft" in st.session_state:
    st.subheader("Your draft")
    draft = st.text_area(
        "Edit your post before publishing",
        key="draft",
        height=380,
        label_visibility="collapsed",
    )

    length = li_len(draft)
    chunks = split_into_linkedin_chunks(format_for_linkedin(draft))
    if length < POST_HARD_LIMIT:
        st.caption(f"{length:,} / {POST_HARD_LIMIT:,} characters - publishes as a single post.")
    else:
        st.caption(
            f"{length:,} characters - over LinkedIn's {POST_HARD_LIMIT:,} limit, so it will be "
            f"published as {len(chunks)} sequential posts (1/{len(chunks)} ... {len(chunks)}/{len(chunks)})."
        )
        with st.expander("Preview chunks"):
            for i, chunk in enumerate(chunks, 1):
                st.text(f"--- Post {i}/{len(chunks)} ({li_len(chunk):,} chars) ---\n{chunk}")

    # ---- Optional image attachment ----
    image_file = st.file_uploader(
        "Attach an image (optional)",
        type=["png", "jpg", "jpeg", "gif"],
        key="post_image",
    )
    alt_text = ""
    if image_file is not None:
        if image_file.size > MAX_IMAGE_BYTES:
            st.error(f"Image is too large ({image_file.size / 1024 / 1024:.1f} MB). Maximum is 10 MB.")
            image_file = None
        else:
            st.image(image_file, width=300)
            alt_text = st.text_input("Image description for accessibility (optional)", key="post_image_alt")
            if len(chunks) > 1:
                st.caption("The image will be attached to the first post (1/N) only.")

    if not connected:
        st.info("Connect LinkedIn above to enable publishing.")

    if st.button(
        "Publish to LinkedIn",
        type="primary",
        disabled=(not connected) or (not draft.strip()),
        **_wide(st.button),
    ):
        final_chunks = split_into_linkedin_chunks(format_for_linkedin(draft))
        total = len(final_chunks)

        image_urn = None
        if image_file is not None:
            try:
                with st.spinner("Uploading image to LinkedIn..."):
                    image_urn = upload_image(
                        st.session_state["li_token"],
                        st.session_state["li_urn"],
                        image_file.getvalue(),
                        image_file.type,
                    )
            except RuntimeError as exc:
                st.error("Image upload failed - nothing was published.")
                st.code(str(exc))
                if "HTTP 401" in str(exc):
                    st.warning("Your LinkedIn session expired. Click Disconnect, then connect again.")
                st.stop()

        for i, chunk in enumerate(final_chunks, 1):
            try:
                resp = publish_post(
                    st.session_state["li_token"],
                    st.session_state["li_urn"],
                    chunk,
                    image_urn=image_urn if i == 1 else None,
                    alt_text=alt_text,
                )
            except requests.RequestException as exc:
                st.error(f"Post {i}/{total} failed - network error")
                st.code(str(exc))
                break

            if resp.status_code in (200, 201):
                post_id = resp.headers.get("x-restli-id", "")
                link = f" [View post](https://www.linkedin.com/feed/update/{post_id}/)" if post_id else ""
                st.success(f"Post {i}/{total} published (HTTP {resp.status_code}).{link}")
                if i < total:
                    time.sleep(1.5)
            else:
                st.error(f"Post {i}/{total} failed - HTTP {resp.status_code}")
                st.code(resp.text or "(empty response body)")
                if resp.status_code == 401:
                    st.warning("Your LinkedIn session expired. Click Disconnect, then connect again.")
                break
