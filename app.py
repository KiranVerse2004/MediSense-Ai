# ==========================================================================
# MediSense AI — Medicine Recommendation System — Streamlit Web Inte-modelrface
# CS619 Final Project (Spring 2026)
# Run with:  streamlit run app.py
#
# This file keeps the ORIGINAL machine-learning / NLP pipeline untouched:
#   - transformer_nlp.py biomedical NER
#   - dl_model.keras disease classifier
#   - knowledge_base.pkl / hallmark.pkl / severity_map.pkl
#   - the conversational intent router, safety-flag logic, hallmark
#     follow-up questions and humanized reply formatting
#
# Added in this version: a lightweight local account system (sign up /
# sign in) backed by SQLite, with salted+hashed passwords, that gates
# access to the app and personalizes greetings with the user's first name.
# A working "Remember me" (persists login across browser refreshes via a
# signed token in the URL query params, verified server-side) has also
# been added below.
#
# FIX (image display): the hero/auth photo previously used
# `object-fit: cover`, which crops the image to fill its box. Changed to
# `object-fit: contain` (with a soft background fill) in every spot the
# hero image is rendered, so the full picture always shows uncropped.
#
# FIX (hero image): the photo is now rendered as a soft, full-bleed
# background of the whole left auth panel (washed with the brand mint
# gradient) instead of a small boxed <img>, so it reads as ambient
# texture behind the headline rather than a separate floating photo card.
# ==========================================================================
import os, re, json, pickle, random, warnings, sqlite3, hashlib, secrets, datetime
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR   = os.path.join(APP_DIR, "models")
DATA_DIR    = os.path.join(APP_DIR, "datasets")
ASSETS_DIR  = os.path.join(APP_DIR, "assets")
AUTH_DB_PATH = os.path.join(APP_DIR, "medisense_users.db")
REMEMBER_COOKIE_DAYS = 30

st.set_page_config(page_title="MediSense AI — Medicine Recommendation System",
                    page_icon="🩺", layout="wide")

# ---------------------------------------------------------------- design tokens
# Premium MediSense healthcare design system.
st.markdown(r"""
<style>
:root {
  --med-teal:#0F766E;
  --med-teal-2:#0E8F84;
  --med-dark:#123C4A;
  --med-ink:#17324D;
  --med-muted:#64748B;
  --med-bg:#F5FAF9;
  --med-mint:#E3F5F1;
  --med-line:#DDE9E6;
  --med-white:#FFFFFF;
}
html, body, [class*="css"] { font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,sans-serif; }
.stApp { background:#F7FBFA; color:var(--med-ink); }
section.main > div.block-container { max-width:1180px; padding-top:1.25rem; padding-bottom:5rem; }

/* ---------------- authenticated application shell ---------------- */
section[data-testid="stSidebar"] { background:#0B2422; border-right:1px solid #061714; }
section[data-testid="stSidebar"] * { color:#EAF6F3; }
/* Turn the sidebar's inner content wrapper into a flex column tall enough
   to fill the viewport, so an element marked .sidebar-bottom-pin (margin-top:
   auto) gets pushed all the way down instead of sitting inline with the rest. */
section[data-testid="stSidebar"] > div:first-child,
section[data-testid="stSidebar"] div[data-testid="stSidebarContent"],
section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"],
section[data-testid="stSidebar"] div.block-container {
  display:flex; flex-direction:column; min-height:100vh;
}
.sidebar-bottom-pin { margin-top:auto !important; padding-top:1rem; }
section[data-testid="stSidebar"] .stButton>button {
  width:100%; text-align:left; border-radius:10px; border:1px solid transparent;
  background:transparent; color:#CFE6E1; padding:.58rem .72rem; font-size:.91rem; font-weight:600;
}
section[data-testid="stSidebar"] .stButton>button:hover { background:#123A35; color:#FFFFFF; border-color:#1B5048; }
section[data-testid="stSidebar"] .nav-active button { background:#16A394 !important; color:#06221F !important; font-weight:750 !important; }
.sidebar-brand { display:flex; gap:.65rem; align-items:center; margin-bottom:1rem; }
.sidebar-brand .mark { width:36px;height:36px;border-radius:10px;background:#16A394;display:flex;align-items:center;justify-content:center;flex-shrink:0;color:white;font-size:1.25rem;font-weight:800; }
.sidebar-brand .name { font-size:1.02rem;font-weight:800;color:#F2FBFA;line-height:1.1; }
.sidebar-brand .role { font-size:.7rem;color:#82AAA2;margin-top:.18rem; }
.sidebar-section-label { font-size:.66rem;letter-spacing:.08em;color:#69958C;font-weight:800;margin:1rem 0 .35rem .15rem;text-transform:uppercase; }
.new-session-btn button { background:#16A394 !important;color:#06221F !important;font-weight:800 !important;border-radius:10px !important;border:none !important; }
.new-session-btn button:hover { background:#20B5A5 !important; }
.sidebar-status { display:flex;align-items:center;gap:.4rem;font-size:.74rem;color:#83AAA2;margin:.15rem 0 .85rem; }
.sidebar-status .dot { width:.45rem;height:.45rem;border-radius:50%;background:#35C4B2;display:inline-block;box-shadow:0 0 0 3px rgba(53,196,178,.12); }
.profile-card { background:#102E2A;border:1px solid #1A4A43;border-radius:12px;padding:.7rem .78rem;margin:.7rem 0 .35rem; }
.profile-card .pname { font-weight:800;font-size:.92rem;color:#F4FCFA; }
.profile-card .pemail { font-size:.7rem;color:#83AAA2;margin-top:.12rem;word-break:break-all; }
.logout-btn button { background:transparent !important;color:#E7A49D !important;border:1px solid #4C2926 !important;font-weight:650 !important; }
.logout-btn button:hover { background:#2A1715 !important; }
.recent-item { font-size:.8rem;color:#9FC4BC;padding:.4rem .6rem;border-radius:8px;margin-bottom:.15rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis; }
hr.sidebar-rule { border:none;border-top:1px solid #173A35;margin:1rem 0; }

.page-eyebrow { display:flex;align-items:center;gap:.48rem;color:#0E8F84;font-weight:800;font-size:.76rem;margin-bottom:.18rem; }
.page-eyebrow .dot { width:.45rem;height:.45rem;border-radius:50%;background:#16A394;display:inline-block; }
.page-title { font-size:1.65rem;font-weight:850;color:#123C4A;margin:0 0 .2rem; }
.page-sub { color:#667987;font-size:.94rem;margin-bottom:1rem; }
.hero-wrap { min-height:68vh;display:flex;flex-direction:column;justify-content:center;align-items:center;padding:1.5rem .8rem;text-align:center; }
.hero-title { font-size:2.45rem;font-weight:850;letter-spacing:-.035em;color:#123C4A;margin-bottom:.65rem; }
.hero-sub { font-size:1rem;color:#657A83;max-width:650px;margin:0 auto;line-height:1.65; }
.hero-med-card { max-width:760px;margin:1.8rem auto 0;border:1px solid #DDEAE7;border-radius:22px;background:#FFFFFF;padding:.55rem;box-shadow:0 18px 45px rgba(18,60,74,.08);overflow:hidden; }
.hero-med-card img { width:100%;height:220px;object-fit:contain;background:#EAF6F3;border-radius:17px;display:block; }
.disclaimer { background:#FFF2F0;border:1px solid #F3D8D3;border-left:4px solid #D9534F;padding:.72rem .95rem;border-radius:9px;font-size:.82rem;color:#66332E; }
.warn-box { background:#FFF7E8;border-left:4px solid #D89B2B;padding:.6rem .9rem;border-radius:7px;font-size:.86rem; }
div[data-testid="stChatMessage"] { padding:.85rem 1.05rem;border-radius:14px;margin-bottom:.65rem;border:1px solid #E3EBE9;box-shadow:0 2px 8px rgba(18,60,74,.025); }
div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarAssistant"]) { background:#FFFFFF; }
div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarUser"]) { background:#EEF7F5;border-color:#D9EAE6; }
div[data-testid="stChatMessageContent"] p { margin:.3rem 0;line-height:1.58;color:#162D38; }
.clinical-tag { display:inline-block;font-size:.66rem;color:#0B6860;font-weight:800;letter-spacing:.07em;background:#E6F6F3;border:1px solid #CBE9E4;padding:.16rem .52rem;border-radius:999px;margin-bottom:.48rem; }
.urgency-pill { display:inline-block;padding:.18rem .58rem;border-radius:999px;font-size:.74rem;font-weight:800; }
div[data-testid="stChatInput"] { border-top:1px solid #E3EBE9; }
div[data-testid="stChatInput"] textarea { border-radius:13px; }

/* ---------------- authentication ---------------- */
.auth-page { width:100%; min-height:calc(100vh - 2rem); background:#FFFFFF; border:1px solid #E3ECE9; border-radius:24px; overflow:hidden; box-shadow:0 22px 70px rgba(18,60,74,.10); }
.auth-left { min-height:760px; background:linear-gradient(145deg,#EAF8F5 0%,#F5FBFA 50%,#E6F5F2 100%); padding:3.25rem 3.2rem 2.3rem; position:relative; overflow:hidden; }
.auth-left:before { content:""; position:absolute; width:420px;height:420px;border-radius:50%;background:rgba(255,255,255,.38);right:-180px;top:-140px; }
.auth-left:after { content:""; position:absolute; width:300px;height:300px;border-radius:50%;background:rgba(22,163,148,.06);left:-170px;bottom:-130px; }
.auth-brand { display:flex;align-items:center;gap:.72rem;position:relative;z-index:1; }
.auth-brand .mark { width:45px;height:45px;border-radius:12px;background:#16A394;color:white;display:flex;align-items:center;justify-content:center;font-size:1.5rem;font-weight:800;box-shadow:0 8px 20px rgba(22,163,148,.18); }
.auth-brand .name { font-size:1.42rem;font-weight:850;color:#123C4A;line-height:1; }
.auth-brand .name span { color:#0E9D91; }
.auth-role { color:#5E7B83;font-size:.78rem;margin:.3rem 0 0; }
.auth-kicker { display:inline-flex;align-items:center;gap:.42rem;margin-top:4.2rem;padding:.35rem .65rem;border-radius:999px;background:rgba(255,255,255,.7);border:1px solid rgba(14,118,110,.12);color:#0B6F67;font-size:.68rem;font-weight:850;letter-spacing:.08em; }
.auth-kicker .pulse { width:.42rem;height:.42rem;border-radius:50%;background:#16A394; }
.auth-headline { position:relative;z-index:1;font-size:2.55rem;font-weight:880;line-height:1.08;letter-spacing:-.045em;color:#123C4A;margin:1rem 0 .9rem;max-width:540px; }
.auth-copy { position:relative;z-index:1;color:#58717A;font-size:.94rem;line-height:1.65;max-width:520px; }
.auth-features { position:relative;z-index:1;display:flex;gap:1.45rem;flex-wrap:wrap;margin-top:1.8rem; }
.auth-feature { display:flex;gap:.5rem;align-items:center;color:#1A4C55;font-size:.76rem;font-weight:750; }
.auth-feature .icon { width:29px;height:29px;border-radius:9px;background:rgba(255,255,255,.78);display:flex;align-items:center;justify-content:center;color:#0E8F84;font-size:.9rem;border:1px solid rgba(14,118,110,.1); }
.auth-photo-wrap { position:absolute;z-index:1;left:3rem;right:3rem;bottom:2.15rem;height:240px;border-radius:22px;overflow:hidden;border:7px solid rgba(255,255,255,.62);box-shadow:0 20px 42px rgba(18,60,74,.12); }
.auth-photo-wrap img { width:100%;height:100%;object-fit:contain;background:#EAF6F3;display:block; }
.auth-photo-overlay { position:absolute;inset:0;background:linear-gradient(90deg,rgba(9,69,65,.03),rgba(255,255,255,.02));pointer-events:none; }
.auth-right { min-height:760px;background:#FFFFFF;padding:2.65rem 3.8rem;display:flex;flex-direction:column; }
.auth-top { display:flex;justify-content:flex-end;align-items:center;gap:.45rem;color:#70838A;font-size:.78rem; }
.auth-top .hint { margin-right:.1rem; }
.auth-main { max-width:500px;width:100%;margin:auto; }
.auth-title { color:#123C4A;font-size:2rem;font-weight:850;letter-spacing:-.035em;margin:0; }
.auth-subtitle { color:#70838A;font-size:.87rem;margin:.35rem 0 1.45rem; }
.auth-mini-note { display:flex;align-items:center;gap:.5rem;color:#6A8087;font-size:.72rem;margin-top:.85rem; }
.auth-mini-note .shield { color:#0E8F84;font-size:.9rem; }
.auth-footer { color:#90A0A5;font-size:.68rem;text-align:center;margin-top:auto;padding-top:1.2rem; }
.auth-right .stTextInput input { height:46px;border-radius:11px;border:1px solid #D9E4E1;background:#FBFDFC;color:#17324D;padding-left:.9rem; }
.auth-right .stTextInput input:focus { border-color:#1A9D92; box-shadow:0 0 0 3px rgba(22,163,148,.10); }
.auth-right .stCheckbox label { font-size:.76rem;color:#536C74; }
.auth-action button { background:#0F8A80 !important;color:#FFFFFF !important;font-weight:800 !important;border:none !important;border-radius:11px !important;height:47px !important;box-shadow:0 9px 20px rgba(15,138,128,.17) !important; }
.auth-action button:hover { background:#0B766E !important; }
.auth-link button { background:transparent !important;border:none !important;color:#0E8F84 !important;font-weight:800 !important;padding:0 !important;font-size:.78rem !important; }
.auth-secondary button { background:#FFFFFF !important;border:1px solid #DCE7E4 !important;color:#45626A !important;border-radius:9px !important;font-weight:700 !important; }
.auth-divider { display:flex;align-items:center;gap:.7rem;margin:1.15rem 0;color:#9BA9AD;font-size:.68rem; }
.auth-divider:before,.auth-divider:after { content:"";height:1px;background:#E5ECEA;flex:1; }
.password-meter { margin:.35rem 0 .75rem; }

@media (max-width:900px) {
  .auth-left { min-height:620px;padding:2rem 1.7rem; }
  .auth-right { min-height:650px;padding:2rem 1.7rem; }
  .auth-headline { font-size:2rem; }
  .auth-photo-wrap { left:1.7rem;right:1.7rem;bottom:1.5rem;height:190px; }
}
</style>""", unsafe_allow_html=True)

DISCLAIMER = ('**Disclaimer.** This system is developed as part of the CS619 Final Year Project and is intended for academic and research purposes. It is **not a medical device** and its output is **not medical advice**. Always consult a qualified healthcare professional before taking any medicine.')

# ==========================================================================
# ACCOUNTS — local SQLite store, salted+hashed passwords (scrypt; legacy PBKDF2 verification supported)
# Nothing here ever stores or returns a plaintext password. The session
# only ever holds {user_id, full_name, first_name, email} once verified.
# ==========================================================================
def init_auth_db():
    conn = sqlite3.connect(AUTH_DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name     TEXT NOT NULL,
            email         TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            salt          TEXT NOT NULL,
            created_at    TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS remember_tokens (
            token       TEXT PRIMARY KEY,
            user_id     INTEGER NOT NULL,
            expires_at  TEXT NOT NULL,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
    """)
    conn.commit()
    conn.close()

def hash_password(password, salt):
    """Secure password KDF using scrypt with a per-user random salt."""
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=bytes.fromhex(salt),
        n=2**14, r=8, p=1, dklen=32,
    )
    return "scrypt$" + digest.hex()

def verify_password(password, stored_hash, salt):
    """Verify current scrypt hashes and retain compatibility with older PBKDF2 accounts."""
    if stored_hash.startswith("scrypt$"):
        candidate = hash_password(password, salt)
    else:
        candidate = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), bytes.fromhex(salt), 200_000
        ).hex()
    return secrets.compare_digest(candidate, stored_hash)

def first_name_of(full_name):
    parts = str(full_name).strip().split()
    return parts[0] if parts else "there"

def valid_email(email):
    return re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email.strip()) is not None

def create_account(full_name, email, password):
    full_name, email = full_name.strip(), email.strip().lower()
    if not full_name:
        return None, "Please enter your full name."
    if not valid_email(email):
        return None, "Please enter a valid email address."
    if len(password) < 8:
        return None, "Password must be at least 8 characters."
    if not re.search(r"[A-Za-z]", password) or not re.search(r"\d", password):
        return None, "Password should contain at least one letter and one number."
    salt = secrets.token_hex(16)
    pwd_hash = hash_password(password, salt)
    conn = sqlite3.connect(AUTH_DB_PATH)
    try:
        cur = conn.execute(
            "INSERT INTO users (full_name, email, password_hash, salt, created_at) VALUES (?,?,?,?,?)",
            (full_name, email, pwd_hash, salt, datetime.datetime.now(datetime.timezone.utc).isoformat()),
        )
        conn.commit()
        user_id = cur.lastrowid
    except sqlite3.IntegrityError:
        conn.close()
        return None, "An account with that email already exists — try signing in instead."
    conn.close()
    return {"user_id": user_id, "full_name": full_name, "first_name": first_name_of(full_name),
            "email": email}, None

def verify_account(email, password):
    email = email.strip().lower()
    conn = sqlite3.connect(AUTH_DB_PATH)
    row = conn.execute(
        "SELECT id, full_name, email, password_hash, salt FROM users WHERE email = ?", (email,)
    ).fetchone()
    conn.close()
    if row is None:
        return None, "No account found with that email."
    user_id, full_name, email, pwd_hash, salt = row
    if not verify_password(password, pwd_hash, salt):
        return None, "Incorrect password."
    return {"user_id": user_id, "full_name": full_name, "first_name": first_name_of(full_name),
            "email": email}, None

def user_by_id(user_id):
    conn = sqlite3.connect(AUTH_DB_PATH)
    row = conn.execute("SELECT id, full_name, email FROM users WHERE id = ?", (user_id,)).fetchone()
    conn.close()
    if row is None:
        return None
    uid, full_name, email = row
    return {"user_id": uid, "full_name": full_name, "first_name": first_name_of(full_name), "email": email}

# -------------------------------------------------- "Remember me" (real, working)
# A random, unguessable token is stored server-side (SQLite) tied to a user
# and an expiry date, and mirrored in the URL's query params. On every load,
# before the login gate, we check the query params for that token: if it's
# present, unexpired, and matches a real row, the user is signed back in
# automatically -- this is what makes the checkbox actually do something
# rather than sit there as decoration.
def issue_remember_token(user_id):
    token = secrets.token_urlsafe(32)
    expires = (datetime.datetime.now(datetime.timezone.utc)
               + datetime.timedelta(days=REMEMBER_COOKIE_DAYS)).isoformat()
    conn = sqlite3.connect(AUTH_DB_PATH)
    conn.execute("INSERT INTO remember_tokens (token, user_id, expires_at) VALUES (?,?,?)",
                 (token, user_id, expires))
    conn.commit()
    conn.close()
    return token

def resolve_remember_token(token):
    if not token:
        return None
    conn = sqlite3.connect(AUTH_DB_PATH)
    row = conn.execute("SELECT user_id, expires_at FROM remember_tokens WHERE token = ?",
                        (token,)).fetchone()
    if row is None:
        conn.close()
        return None
    user_id, expires_at = row
    if datetime.datetime.fromisoformat(expires_at) < datetime.datetime.now(datetime.timezone.utc):
        conn.execute("DELETE FROM remember_tokens WHERE token = ?", (token,))
        conn.commit()
        conn.close()
        return None
    conn.close()
    return user_by_id(user_id)

def revoke_remember_token(token):
    if not token:
        return
    conn = sqlite3.connect(AUTH_DB_PATH)
    conn.execute("DELETE FROM remember_tokens WHERE token = ?", (token,))
    conn.commit()
    conn.close()

init_auth_db()

# ---------------------------------------------------------------- auth gate
st.session_state.setdefault("auth_user", None)
st.session_state.setdefault("session_kind", None)  # "signup" | "login" | "new_session"

# Auto-login from a "Remember me" token still present in the URL, if we
# don't already have a live session (e.g. the tab was refreshed/reopened).
if st.session_state.auth_user is None:
    _remember_token = st.query_params.get("remember")
    if _remember_token:
        _restored = resolve_remember_token(_remember_token)
        if _restored:
            st.session_state.auth_user = _restored
            st.session_state.session_kind = "login"
        else:
            st.query_params.pop("remember", None)

def do_logout():
    _token = st.query_params.get("remember")
    if _token:
        revoke_remember_token(_token)
    st.query_params.pop("remember", None)
    for key in ("auth_user", "session_kind", "messages", "active_symptoms",
                "asked_hallmarks", "awaiting_followup", "recent_queries", "page"):
        st.session_state.pop(key, None)

def password_strength(pwd):
    """Simple, dependency-free strength estimate -> (level 0-4, label)."""
    if not pwd:
        return 0, "Weak"
    score = 0
    if len(pwd) >= 8:  score += 1
    if len(pwd) >= 12: score += 1
    if re.search(r"[A-Z]", pwd) and re.search(r"[a-z]", pwd): score += 1
    if re.search(r"\d", pwd): score += 1
    if re.search(r"[^\w\s]", pwd): score += 1
    level = min(score, 4)
    labels = ["Weak", "Weak", "Fair", "Good", "Strong"]
    return level, labels[level]

def strength_bar_html(level, label):
    colors = {0: "#C0453D", 1: "#C0453D", 2: "#C7860B", 3: "#17A398", 4: "#0E7A6B"}
    segs = "".join(
        f'<div style="flex:1;height:5px;border-radius:3px;'
        f'background:{colors[level] if i < level else "#E4E9E8"};"></div>'
        for i in range(4)
    )
    tick_labels = "".join(
        f'<span style="flex:1;text-align:center;color:{"#12211F" if i+1==level else "#9AA6A5"};'
        f'font-weight:{"700" if i+1==level else "400"};">{t}</span>'
        for i, t in enumerate(["Weak", "Fair", "Good", "Strong"])
    )
    return (f'<div style="margin:.35rem 0 .1rem 0;">'
            f'<div style="display:flex;gap:5px;margin-bottom:.3rem;">{segs}</div>'
            f'<div style="display:flex;font-size:.68rem;">{tick_labels}</div></div>')

MEDI_CROSS_MARK = ('<svg width="42" height="42" viewBox="0 0 40 40">'
                    '<rect width="40" height="40" rx="10" fill="#17A398"/>'
                    '<path d="M20 10v20M10 20h20" stroke="#FFFFFF" stroke-width="4.5" '
                    'stroke-linecap="round"/></svg>')

ICON_SHIELD = ('<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#17A398" '
               'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
               '<path d="M12 3l7 3v6c0 4.5-3 8-7 9-4-1-7-4.5-7-9V6l7-3z"/><path d="M9 12l2 2 4-4"/></svg>')
ICON_BOOK = ('<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#17A398" '
             'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
             '<path d="M4 5a2 2 0 012-2h6v18H6a2 2 0 01-2-2V5z"/><path d="M12 3h6a2 2 0 012 2v14a2 2 0 01-2 2h-6"/></svg>')
ICON_HEART = ('<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#17A398" '
              'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
              '<path d="M12 21s-7-4.35-9.5-9C1 8 3 4 7 4c2 0 4 1 5 3 1-2 3-3 5-3 4 0 6 4 4.5 8-2.5 4.65-9.5 9-9.5 9z"/></svg>')

AUTH_ILLUSTRATION = """
<svg width="260" height="220" viewBox="0 0 260 220" xmlns="http://www.w3.org/2000/svg">
  <ellipse cx="130" cy="192" rx="112" ry="14" fill="#D8EFEA"/>
  <path d="M205 60c10-25 35-30 45-20-5 25-30 35-45 20z" fill="#BFE3D8"/>
  <path d="M215 70c14-10 32-4 34 8-14 10-32 4-34-8z" fill="#A9D7C9"/>
  <rect x="150" y="80" width="60" height="90" rx="8" fill="#FFFFFF" stroke="#0E2B27" stroke-width="2.5"/>
  <rect x="168" y="62" width="24" height="20" rx="3" fill="#FFFFFF" stroke="#0E2B27" stroke-width="2.5"/>
  <rect x="150" y="118" width="60" height="10" fill="#17A398" opacity="0.15"/>
  <rect x="40" y="120" width="80" height="46" rx="10" fill="#FFFFFF" stroke="#0E2B27" stroke-width="2.5"/>
  <circle cx="58" cy="143" r="9" fill="#17A398"/>
  <circle cx="82" cy="143" r="9" fill="#BFE3D8" stroke="#0E2B27" stroke-width="1.5"/>
  <circle cx="106" cy="143" r="9" fill="#17A398"/>
  <circle cx="35" cy="185" r="7" fill="#17A398"/>
  <circle cx="52" cy="192" r="6" fill="#BFE3D8" stroke="#0E2B27" stroke-width="1.5"/>
  <rect x="115" y="176" width="18" height="9" rx="4.5" fill="#17A398" transform="rotate(-15 115 176)"/>
  <path d="M70 40c0 20 0 34 20 34s20-14 20-34" stroke="#0E2B27" stroke-width="4" stroke-linecap="round" fill="none"/>
  <path d="M90 74c0 22 14 30 30 30s30-14 30-40" stroke="#17A398" stroke-width="4" stroke-linecap="round" fill="none"/>
  <circle cx="70" cy="36" r="6" fill="#0E2B27"/>
  <circle cx="110" cy="36" r="6" fill="#0E2B27"/>
  <circle cx="150" cy="64" r="12" fill="#FFFFFF" stroke="#17A398" stroke-width="4"/>
  <circle cx="150" cy="64" r="4" fill="#17A398"/>
</svg>
"""

if st.session_state.auth_user is None:
    st.session_state.setdefault("auth_mode", "login")
    st.session_state.setdefault("show_forgot", False)

    # Authentication page: native Streamlit columns/widgets + CSS. Avoids
    # cross-block HTML wrappers, which can otherwise appear as literal markup.
    st.markdown("""
    <style>
      header[data-testid="stHeader"] { display:none; }
      [data-testid="stSidebarCollapsedControl"] { display:none; }
      section.main > div.block-container { max-width:1240px !important; padding:1rem 1.1rem 2rem !important; }
      .auth-shell-left-marker { display:none; }
      div[data-testid="stColumn"]:has(.auth-shell-left-marker) { background:linear-gradient(145deg,#EAF8F5 0%,#F7FCFB 54%,#E3F5F1 100%); background-size:cover; background-position:center 38%; background-repeat:no-repeat; border:1px solid #DCECE8; border-radius:24px; min-height:760px; padding:3rem 3rem 2.2rem; box-sizing:border-box; position:relative; overflow:hidden; }
      div[data-testid="stColumn"]:has(.auth-shell-left-marker):before { content:""; position:absolute; width:430px;height:430px;border-radius:50%;background:rgba(255,255,255,.42);right:-180px;top:-150px; }
      div[data-testid="stColumn"]:has(.auth-shell-right-marker) { background:#FFFFFF; border:1px solid #E3ECE9; border-radius:24px; min-height:760px; padding:2.7rem 3.4rem; box-sizing:border-box; box-shadow:0 18px 55px rgba(18,60,74,.07); }
      .auth-logo { display:flex;align-items:center;gap:.7rem;position:relative;z-index:2; }
      .auth-logo-mark { width:45px;height:45px;border-radius:12px;background:#16A394;color:#fff;display:flex;align-items:center;justify-content:center;font-size:1.55rem;font-weight:850;box-shadow:0 8px 20px rgba(22,163,148,.18); }
      .auth-logo-name { font-size:1.4rem;font-weight:850;color:#123C4A;line-height:1; }
      .auth-logo-name span { color:#0E9D91; }
      .auth-role { color:#5E7B83;font-size:.75rem;margin-top:.28rem; }
      .auth-kicker { display:inline-flex;align-items:center;gap:.42rem;margin-top:4rem;padding:.34rem .64rem;border-radius:999px;background:rgba(255,255,255,.72);border:1px solid rgba(14,118,110,.13);color:#0B6F67;font-size:.66rem;font-weight:850;letter-spacing:.08em;position:relative;z-index:2; }
      .auth-kicker-dot { width:.42rem;height:.42rem;border-radius:50%;background:#16A394; }
      .auth-headline { position:relative;z-index:2;font-size:2.5rem;font-weight:880;line-height:1.08;letter-spacing:-.045em;color:#123C4A;margin:1rem 0 .85rem; }
      .auth-copy { position:relative;z-index:2;color:#58717A;font-size:.92rem;line-height:1.65;max-width:520px; }
      .auth-feature-row { position:relative;z-index:2;display:flex;gap:1.15rem;flex-wrap:wrap;margin-top:1.65rem;margin-bottom:1.2rem; }
      .auth-feature { display:flex;align-items:center;gap:.42rem;color:#1A4C55;font-size:.73rem;font-weight:750; }
      .auth-feature-icon { width:27px;height:27px;border-radius:8px;background:rgba(255,255,255,.82);border:1px solid rgba(14,118,110,.10);display:flex;align-items:center;justify-content:center;color:#0E8F84; }
      .auth-right-top { text-align:right;color:#71858C;font-size:.77rem;margin-bottom:3.3rem; }
      .auth-main-title { color:#123C4A;font-size:2rem;font-weight:850;letter-spacing:-.035em;margin-bottom:.28rem; }
      .auth-main-sub { color:#71858C;font-size:.85rem;margin-bottom:1.35rem; }
      .auth-right .stTextInput input { height:46px;border-radius:11px;border:1px solid #D8E5E1;background:#FBFDFC;color:#17324D;padding-left:.9rem; }
      .auth-right .stTextInput input:focus { border-color:#1A9D92; box-shadow:0 0 0 3px rgba(22,163,148,.10); }
      .auth-right .stCheckbox label { font-size:.76rem;color:#536C74; }
      .auth-action button { background:#0F8A80 !important;color:#FFFFFF !important;font-weight:800 !important;border:none !important;border-radius:11px !important;height:47px !important;box-shadow:0 9px 20px rgba(15,138,128,.16) !important; }
      .auth-action button:hover { background:#0B766E !important; }
      .auth-link button { background:transparent !important;border:none !important;color:#0E8F84 !important;font-weight:800 !important;padding:0 !important;font-size:.78rem !important; }
      .auth-note { display:flex;align-items:center;gap:.45rem;color:#71858C;font-size:.7rem;margin-top:.85rem; }
      .auth-note-icon { color:#0E8F84;font-weight:900; }
      .auth-footer { color:#9AA8AC;font-size:.66rem;text-align:center;margin-top:2rem; }
      .password-meter { margin:.35rem 0 .75rem; }
      @media (max-width:900px) { div[data-testid="stColumn"]:has(.auth-shell-left-marker),div[data-testid="stColumn"]:has(.auth-shell-right-marker) { min-height:auto; border-radius:18px; } div[data-testid="stColumn"]:has(.auth-shell-left-marker) { padding:2rem 1.5rem; } div[data-testid="stColumn"]:has(.auth-shell-right-marker) { padding:2rem 1.5rem; } .auth-kicker { margin-top:2rem; } .auth-headline { font-size:2rem; } .auth-right-top { margin-bottom:2rem; } }
    </style>
    """, unsafe_allow_html=True)

    hero_image = os.path.join(ASSETS_DIR, "medisense_medical_hero.png")
    has_hero_image = os.path.exists(hero_image)

    left_col, right_col = st.columns([1.02, .98], gap="large")

    with left_col:
        st.markdown('<span class="auth-shell-left-marker"></span>', unsafe_allow_html=True)
        st.markdown(
            '<div class="auth-logo">'
            '<div class="auth-logo-mark">+</div>'
            '<div><div class="auth-logo-name">MediSense <span>AI</span></div>'
            '<div class="auth-role">AI-Powered Medicine Recommendation &amp; Health Assistance System</div></div>'
            '</div>'
            '<div class="auth-kicker"><span class="auth-kicker-dot"></span> INTELLIGENT HEALTH ASSISTANCE</div>'
            '<div class="auth-headline">Understand your symptoms.<br>Make informed health decisions.</div>'
            '<div class="auth-copy">Tell MediSense how you are feeling in your own words. The system combines biomedical NLP with trained machine-learning models to identify possible conditions and surface relevant medicine information.</div>'
            '<div class="auth-feature-row">'
            '<div class="auth-feature"><span class="auth-feature-icon">✦</span>Smart Analysis</div>'
            '<div class="auth-feature"><span class="auth-feature-icon">▣</span>Medicine Information</div>'
            '<div class="auth-feature"><span class="auth-feature-icon">♡</span>Personalised Experience</div>'
            '</div>', unsafe_allow_html=True)
        if has_hero_image:
            import base64
            with open(hero_image, "rb") as _img_file:
                _img64 = base64.b64encode(_img_file.read()).decode("ascii")
            # The photo becomes the soft, full-bleed backdrop of the whole
            # left panel — washed with the brand mint gradient — instead of
            # a small boxed <img>, so it reads as ambient texture behind the
            # headline rather than a separate floating photo card.
            st.markdown(f"""
            <style>
            div[data-testid="stColumn"]:has(.auth-shell-left-marker) {{
                background-image:
                  linear-gradient(145deg, rgba(234,248,245,.55) 0%, rgba(247,252,251,.43) 55%, rgba(227,245,241,.55) 100%),
                  url('data:image/png;base64,{_img64}');
            }}
            </style>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f'<div style="text-align:center;margin-top:1.5rem;">{AUTH_ILLUSTRATION}</div>',
                        unsafe_allow_html=True)
            st.caption(f"Hero photo not found — place it at: {hero_image}")

    with right_col:
        st.markdown('<span class="auth-shell-right-marker"></span>', unsafe_allow_html=True)
        if st.session_state.auth_mode == "login":
            st.markdown('<div class="auth-right-top">New here? &nbsp; <strong style="color:#0E8F84;">Create an account below</strong></div>', unsafe_allow_html=True)
            st.markdown('<div class="auth-main-title">Welcome back</div>', unsafe_allow_html=True)
            st.markdown('<div class="auth-main-sub">Sign in to continue to your MediSense health workspace.</div>', unsafe_allow_html=True)

            in_email = st.text_input("Email address", placeholder="you@example.com", key="in_email")
            in_pwd = st.text_input("Password", type="password", placeholder="Enter your password", key="in_pwd")
            c1, c2 = st.columns([1,1])
            with c1:
                st.checkbox("Remember me", key="remember_me")
            with c2:
                st.markdown('<div class="auth-link" style="text-align:right;">', unsafe_allow_html=True)
                if st.button("Forgot password?", key="forgot_pwd"):
                    st.session_state.show_forgot = not st.session_state.show_forgot
                st.markdown('</div>', unsafe_allow_html=True)
            if st.session_state.show_forgot:
                st.info("Password reset is not connected to email delivery in this academic build. Contact the system administrator to reset an account password.")
            st.markdown('<div class="auth-action">', unsafe_allow_html=True)
            sign_in_clicked = st.button("Sign In  →", key="signin_btn", use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            if sign_in_clicked:
                user, err = verify_account(in_email, in_pwd)
                if err:
                    st.error(err)
                else:
                    st.session_state.auth_user = user
                    st.session_state.session_kind = "login"
                    if st.session_state.get("remember_me"):
                        token = issue_remember_token(user["user_id"])
                        st.query_params["remember"] = token
                    st.rerun()
            st.markdown('<div class="auth-note"><span class="auth-note-icon">✓</span>Your password is protected with salted password hashing and is never shown in your profile.</div>', unsafe_allow_html=True)
            st.markdown('<div class="auth-footer">MediSense AI · Academic &amp; Research Project · Not a substitute for professional medical advice</div>', unsafe_allow_html=True)

            # Give first-time visitors a clean, visible route to registration.
            st.markdown('<div style="text-align:center;color:#8A9AA0;font-size:.75rem;margin-top:1.1rem;">New to MediSense?</div>', unsafe_allow_html=True)
            st.markdown('<div class="auth-link" style="text-align:center;">', unsafe_allow_html=True)
            if st.button("Create your account →", key="to_signup_bottom", use_container_width=True):
                st.session_state.auth_mode = "signup"
                st.session_state.show_forgot = False
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="auth-right-top">Already registered? &nbsp; <strong style="color:#0E8F84;">Sign in below</strong></div>', unsafe_allow_html=True)
            st.markdown('<div class="auth-main-title">Create your MediSense account</div>', unsafe_allow_html=True)
            st.markdown('<div class="auth-main-sub">Start a personalised health-assistance experience.</div>', unsafe_allow_html=True)
            up_name = st.text_input("Full name", placeholder="Your full name", key="up_name")
            up_email = st.text_input("Email address", placeholder="you@example.com", key="up_email")
            up_pwd = st.text_input("Password", type="password", placeholder="Create a strong password", key="up_pwd")
            level, label = password_strength(up_pwd)
            st.markdown(strength_bar_html(level, label), unsafe_allow_html=True)
            up_pwd2 = st.text_input("Confirm password", type="password", placeholder="Re-enter your password", key="up_pwd2")
            agree = st.checkbox("I agree to the Terms of Service and Privacy Policy", key="agree_terms")
            st.markdown('<div class="auth-action">', unsafe_allow_html=True)
            create_clicked = st.button("Create Account  →", key="signup_btn", use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            if create_clicked:
                if not agree:
                    st.error("Please agree to the Terms of Service and Privacy Policy to continue.")
                elif up_pwd != up_pwd2:
                    st.error("Passwords don't match. Please check both password fields.")
                else:
                    user, err = create_account(up_name, up_email, up_pwd)
                    if err:
                        st.error(err)
                    else:
                        st.session_state.auth_user = user
                        st.session_state.session_kind = "signup"
                        st.rerun()
            st.markdown('<div class="auth-note"><span class="auth-note-icon">✓</span>Your first name will be used naturally in your MediSense greeting after sign-in.</div>', unsafe_allow_html=True)
            st.markdown('<div class="auth-footer">MediSense AI · Academic &amp; Research Project · Not a substitute for professional medical advice</div>', unsafe_allow_html=True)
            st.markdown('<div class="auth-link" style="text-align:center;margin-top:1.1rem;">', unsafe_allow_html=True)
            if st.button("← Back to Sign In", key="to_login_bottom", use_container_width=True):
                st.session_state.auth_mode = "login"
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

    st.stop()

CURRENT_USER = st.session_state.auth_user
FIRST_NAME = CURRENT_USER["first_name"]

# ---------------------------------------------------------------- ML pipeline loading
from tensorflow import keras
from transformer_nlp import MODEL_NAME, extract_transformer_symptoms, load_transformer

@st.cache_resource(show_spinner="Loading Hugging Face Transformer…")
def load_hf_transformer():
    return load_transformer()

@st.cache_resource(show_spinner="Loading trained models…")
def load_artefacts():
    def pkl(name):
        with open(os.path.join(MODEL_DIR, name), "rb") as f:
            return pickle.load(f)
    model   = keras.models.load_model(os.path.join(MODEL_DIR, "dl_model.keras"))
    metrics = json.load(open(os.path.join(MODEL_DIR, "metrics.json")))
    return {
        "model"      : model,
        "rf"         : pkl("rf_model.pkl"),
        "symptoms"   : pkl("symptom_columns.pkl"),
        "classes"    : pkl("disease_classes.pkl"),
        "kb"         : pkl("knowledge_base.pkl"),
        "hallmark"   : pkl("hallmark.pkl"),
        "severity"   : pkl("severity_map.pkl"),
        "metrics"    : metrics,
    }

@st.cache_data(show_spinner=False)
def load_dataset():
    return pd.read_csv(os.path.join(DATA_DIR, "cleaned_training.csv"))

try:
    A = load_artefacts()
except Exception as exc:
    st.error(f"Could not load the trained artefacts from `{MODEL_DIR}/`.\n\n"
             f"Please run **Medicine_Recommendation_System.ipynb** first "
             f"(it trains the models and writes this folder).\n\nDetails: {exc}")
    st.stop()

SYMPTOM_COLUMNS = A["symptoms"]; DISEASE_CLASSES = A["classes"]
KB = A["kb"]; HALLMARK = A["hallmark"]; SEVERITY_MAP = A["severity"]

# ---------------------------------------------------------------- engine (UNCHANGED)
POSITION_DECAY, TOP_K = 0.25, 3

INTERACTION_RULES = {
    "peptic ulcer disease": ["ibuprofen","aspirin","nsaid","naproxen","diclofenac"],
    "hypertension"        : ["decongestant","pseudoephedrine","nsaid","ibuprofen"],
    "diabetes"            : ["corticosteroid","prednisone","cough syrup","steroid"],
    "chronic cholestasis" : ["paracetamol","acetaminophen","statin"],
    "hepatitis b"         : ["paracetamol","acetaminophen","statin"],
    "hepatitis c"         : ["paracetamol","acetaminophen","statin"],
    "jaundice"            : ["paracetamol","acetaminophen"],
    "aids"                : ["immunosuppressant","corticosteroid"],
    "bronchial asthma"    : ["aspirin","beta blocker","nsaid","ibuprofen"],
    "heart attack"        : ["nsaid","ibuprofen","decongestant"],
}
PREFERENCE_RULES = {
    "Avoid antibiotics unless essential": ["cillin","mycin","cycline","floxacin",
                                           "antibiotic","cephalosporin","metronidazole"],
    "Avoid steroids"                    : ["steroid","prednisone","cortico","dexamethasone"],
    "Prefer over-the-counter only"      : ["injection","immunotherapy","chemotherapy",
                                           "antiviral","insulin","surgery"],
    "Avoid NSAIDs"                      : ["ibuprofen","aspirin","naproxen","nsaid","diclofenac"],
}

def canonical(t):
    t = re.sub(r"[^a-z0-9\s()]", " ", str(t).lower().strip())
    return re.sub(r"\s+", " ", t).strip()

def severity_score(sym):
    w = [SEVERITY_MAP.get(s, 0) for s in sym]; w = [x for x in w if x > 0]
    return round(float(np.mean(w)), 2) if w else 0.0

def urgency_band(s):
    if s >= 5.0: return "HIGH — seek medical attention promptly", "#C0453D"
    if s >= 3.5: return "MODERATE — consult a doctor soon", "#C7860B"
    return "LOW — self-care may be sufficient", "#17A398"

def safety_flags(med, history, conditions, prefs):
    flags, m = [], med.lower()
    for item in list(history) + list(conditions):
        for trig in INTERACTION_RULES.get(canonical(item), []):
            if trig in m:
                flags.append(f"May be unsuitable with **{item}**"); break
    for p in prefs:
        if any(t in m for t in PREFERENCE_RULES.get(p, [])):
            flags.append(f"Conflicts with your preference: *{p}*")
    return sorted(set(flags))

def extract_symptoms_with_transformer(user_text):
    if not str(user_text).strip():
        return {"symptoms": [], "entities": [], "matches": [], "transformer_used": False, "error": None}
    try:
        load_hf_transformer()
        out = extract_transformer_symptoms(user_text, SYMPTOM_COLUMNS)
        out["transformer_used"] = True
        out["error"] = None
        return out
    except Exception as exc:
        return {"symptoms": [], "entities": [], "matches": [],
                "transformer_used": False, "error": str(exc)}

def extract_symptoms_lexical(user_text):
    text = canonical(user_text)
    found = []
    for symptom in SYMPTOM_COLUMNS:
        readable = symptom.replace("_", " ").lower()
        if readable in text:
            found.append(symptom)

    aliases = {
        "shivering": ["shivering", "shiver", "shivering chills"],
        "chills": ["chills", "chill"],
        "high_fever": ["high fever", "very high fever"],
        "mild_fever": ["mild fever", "low fever"],
        "continuous_sneezing": ["continuous sneezing", "constant sneezing"],
        "cough": ["cough", "coughing"],
        "headache": ["headache", "head pain"],
        "stomach_pain": ["stomach pain", "stomach ache"],
        "vomiting": ["vomiting", "throwing up"],
        "fatigue": ["fatigue", "tired", "tiredness"],
        "restlessness": ["restlessness", "restless"],
        "cold_hands_and_feets": ["cold hands and feet", "cold hands", "cold feet"],
    }
    for symptom, words in aliases.items():
        if symptom in SYMPTOM_COLUMNS and any(word in text for word in words):
            found.append(symptom)
    return list(dict.fromkeys(found))

def recommend(symptoms, history, conditions, prefs):
    vec = np.zeros(len(SYMPTOM_COLUMNS), dtype=np.float32)
    matched = []
    for s in symptoms:
        if s in SYMPTOM_COLUMNS:
            vec[SYMPTOM_COLUMNS.index(s)] = 1.0; matched.append(s)
    if not matched:
        return None

    probs = A["model"].predict(vec.reshape(1, -1), verbose=0)[0]
    order = probs.argsort()[::-1][:TOP_K]
    diffs = [{"disease": DISEASE_CLASSES[i],
              "confidence": round(float(probs[i]) * 100, 2)} for i in order]
    predicted, confidence = diffs[0]["disease"], diffs[0]["confidence"]

    scores, prov = {}, {}
    for c in diffs:
        p = c["confidence"] / 100.0
        for i, med in enumerate(KB.get(c["disease"], {}).get("medications", [])):
            scores[med] = scores.get(med, 0.0) + p * (1.0 / (1.0 + POSITION_DECAY * i))
            prov.setdefault(med, []).append(c["disease"])
    total = sum(scores.values()) or 1.0
    ranked = [{"rank": r, "medicine": m, "score": round(s / total * 100, 2),
               "indicated_for": sorted(set(prov[m])),
               "warnings": safety_flags(m, history, conditions, prefs)}
              for r, (m, s) in enumerate(sorted(scores.items(), key=lambda kv: -kv[1]), 1)]

    hall = HALLMARK.get(predicted, [])
    overlap = [s for s in matched if s in hall]
    expl = (f"{len(overlap)} of your {len(matched)} reported symptom(s) "
            f"({', '.join(s.replace('_',' ') for s in overlap[:5]) or 'none directly'}) "
            f"are hallmark indicators of **{predicted}**. "
            f"The model assigns this condition **{confidence:.1f}%** confidence.")
    if confidence < 60:
        expl += " Confidence is moderate — review the alternative conditions below."

    sev = severity_score(matched)
    info = KB.get(predicted, {})
    return {"predicted": predicted, "confidence": confidence, "differentials": diffs,
            "matched": matched, "severity": sev, "urgency": urgency_band(sev),
            "explanation": expl, "description": info.get("description", ""),
            "ranked": ranked, "precautions": info.get("precautions", []),
            "diet": info.get("diet", []), "workout": info.get("workout", [])}

def format_chat_reply(res, detected, top_n):
    symptom_phrase = ", ".join(s.replace("_", " ") for s in detected)
    band, color = res["urgency"]

    lines = []
    lines.append('<span class="clinical-tag">CLINICAL SUMMARY</span>')
    lines.append("")

    lines.append(f"I'm sorry you're not feeling well. Based on what you've shared — "
                 f"*{symptom_phrase}* — here's what the system found.")
    lines.append("")

    lines.append(
        f"**Possible condition:** {res['predicted']}  \n"
        f"**Model confidence:** {res['confidence']:.1f}%\n\n"
        f"This is a possible condition based on the patterns in your symptoms — "
        f"it isn't a confirmed diagnosis, since several illnesses can share similar symptoms."
    )
    lines.append("")

    lines.append(f"**Why this result:** {res['explanation']}")
    lines.append("")

    if res["ranked"]:
        lines.append("**Medicine information from the project's knowledge base:**")
        for m in res["ranked"][:top_n]:
            entry = f"- **{m['medicine']}** — commonly associated with {', '.join(m['indicated_for'])}."
            lines.append(entry)
            for w in m["warnings"]:
                lines.append(f"  - ⚠️ {w}")
        lines.append("")

    if res["precautions"]:
        lines.append("**Precautions:**")
        lines.extend(f"- {p}" for p in res["precautions"])
        lines.append("")
    if res["diet"]:
        lines.append("**Diet suggestions:**")
        lines.extend(f"- {d}" for d in res["diet"])
        lines.append("")
    if res["workout"]:
        lines.append("**Lifestyle tips:**")
        lines.extend(f"- {w}" for w in res["workout"])
        lines.append("")

    lines.append(f'<span class="urgency-pill" style="background:{color}22;color:{color};">{band}</span>')
    lines.append("")
    lines.append(DISCLAIMER)

    return "\n".join(lines)

# ---------------------------------------------------------------- conversational intent router
GREETING_PATTERNS = ["hi", "hello", "hey", "hiya", "yo", "salam", "assalamualaikum",
                      "asalamalaikum", "assalam o alaikum", "good morning",
                      "good afternoon", "good evening"]
GRATITUDE_PATTERNS = ["thanks", "thank you", "thankyou", "thank u",
                       "appreciate it", "thats helpful", "much appreciated"]
GOODBYE_PATTERNS = ["bye", "bye bye", "goodbye", "good bye", "see you",
                     "see you later", "see ya", "see ya later", "take care",
                     "gotta go", "got to go", "have to go", "i have to go",
                     "gtg", "talk to you later", "talk later", "later",
                     "ok bye", "okay bye", "alright bye", "im leaving",
                     "i am leaving", "good night", "night night", "night"]
SMALLTALK_PATTERNS = ["how are you", "how re you", "how you doing",
                       "what are you", "who are you", "what can you do",
                       "what do you do", "are you a bot", "are you human",
                       "are you ai"]
HELP_PATTERNS = ["help", "how does this work", "how do i use this",
                  "what should i enter", "how do i use you", "instructions",
                  "how to use"]
OFFTOPIC_PATTERNS = ["weather", "tell me a joke", "joke", "football score",
                      "cricket score", "who won the match", "capital of",
                      "president of", "prime minister of", "stock price",
                      "exchange rate", "translate this", "play a song",
                      "current time", "news today"]

RULE_INTENTS = [
    ("greeting", GREETING_PATTERNS),
    ("gratitude", GRATITUDE_PATTERNS),
    ("goodbye", GOODBYE_PATTERNS),
    ("small_talk", SMALLTALK_PATTERNS),
    ("help", HELP_PATTERNS),
    ("off_topic", OFFTOPIC_PATTERNS),
]

# Each conversational moment has a "with name" and "without name" pool.
# A helper below picks between them so the name shows up occasionally and
# at meaningful moments (goodbye, first greeting) rather than every turn.
GREETING_WITH_NAME = [
    "Hi {name}! How are you feeling today? If something's bothering you, just describe it in your own words.",
    "Hey {name}! Tell me what you've been experiencing, and I'll take a look.",
    "Hi {name}, what are you experiencing today?",
]
GREETING_WITHOUT_NAME = [
    "Hello! What's been going on with you today? Tell me about any symptoms whenever you're ready.",
    "Hi there! If you're feeling unwell, just describe your symptoms in your own words — no medical terms needed.",
]
SALAM_WITH_NAME = ["Walaikum assalam, {name}! How are you feeling today? Tell me if something's bothering you."]
SALAM_WITHOUT_NAME = ["Walaikum assalam! What's been going on with you — feel free to describe any symptoms."]

GRATITUDE_WITH_NAME = [
    "You're very welcome, {name}. Take care, and reach out anytime you're not feeling well.",
    "Glad that helped, {name}. Let me know if anything else comes up.",
]
GRATITUDE_WITHOUT_NAME = [
    "You're welcome. Take care of yourself, and let me know if anything else comes up.",
    "Glad that helped. Feel free to tell me if you notice any other symptoms.",
]

GOODBYE_WITH_NAME = [
    "Take care, {name}! I'll be here if you need help understanding any symptoms later.",
    "Bye {name}! Wishing you a quick recovery if you've been unwell.",
    "Goodbye for now, {name} — look after yourself, and come back anytime you're not feeling well.",
]
GOODBYE_WITHOUT_NAME = [
    "Take care! If you need help understanding any symptoms later, I'll be here.",
]

SMALLTALK_WITH_NAME = [
    "I'm doing well, {name}, thanks for asking. How are you feeling today?",
    "I'm MediSense AI, {name} — I compare the symptoms you describe against a set of trained models. How are you feeling today?",
]
SMALLTALK_WITHOUT_NAME = [
    "I'm doing well, thanks for asking. More importantly, how are you feeling? Tell me if something's bothering you.",
    "I'm a health assistant for this project. I can't diagnose anything, but I can look at symptoms you describe and share what the system's models suggest. What's going on with you?",
]

HELP_RESPONSES = [
    "Just describe what you're feeling in plain language — for example, \"I have a fever and a sore throat.\" I'll compare your symptoms with the conditions the system has been trained on.",
    "You don't need any medical terms. Tell me what's bothering you the way you'd tell a friend, and I'll take it from there.",
    "Describe your symptoms in your own words — how long you've had them and how they feel helps too. I'll match them against the system's trained models and share a possible condition.",
]
OFFTOPIC_RESPONSES = [
    "That's outside what I'm built for — I'm focused on health and symptoms. If something's bothering you physically, I'm glad to help with that.",
    "I'm not able to help with that one — my training is centred on symptoms and possible health conditions. Is there anything you've been feeling that you'd like to talk through?",
]
UNCLEAR_RESPONSES = [
    "I'm not quite sure what you're experiencing yet. Could you tell me a little more about how you're feeling?",
    "I didn't quite catch what symptom you're describing. Just tell me what you're feeling in your own words.",
    "No worries if you're not sure what's wrong — just describe how you're feeling and I'll try to help.",
    "Could you tell me a bit more about what's bothering you? Even a rough description helps.",
]
GIBBERISH_RESPONSES = [
    "Hmm, that one didn't quite come through as a message I could read. Mind trying again in your own words?",
    "I don't think that sent properly — could you type out how you're feeling for me?",
    "That didn't look like it came through right. What's going on with you today?",
    "I couldn't quite make sense of that. Could you tell me what's bothering you, in a sentence or two?",
]
CONTINUATION_ACK = [
    "Thanks for letting me know.",
    "Got it, thank you.",
    "Thanks for sharing that.",
]

def pick_reply(with_name_templates, without_name_templates, name, name_weight=0.55):
    """Occasionally personalize a reply; always falls back gracefully if
    there's no name, and never stacks the name into every sentence."""
    if name and random.random() < name_weight:
        return random.choice(with_name_templates).format(name=name)
    return random.choice(without_name_templates)

def canonical_intent_text(t):
    t = re.sub(r"[^a-z0-9\s']", " ", str(t).lower())
    return re.sub(r"\s+", " ", t).strip()

def is_probable_gibberish(clean_text):
    """
    Cheap, dependency-free heuristic for "not really a word" input such as
    keyboard mashing ("asdfgh", "kjhgf") -- as opposed to a real sentence
    that simply doesn't describe a symptom (that stays UNCLEAR_RESPONSES).
    Only fires on short, single/double "word" inputs so it never swallows
    a genuine sentence.
    """
    tokens = clean_text.split()
    if not tokens or len(tokens) > 2:
        return False
    for tok in tokens:
        if len(tok) < 3:
            return False
        if not tok.isalpha():
            return False
        vowels = sum(ch in "aeiou" for ch in tok)
        if vowels == 0:
            return True
        run = 0
        for ch in tok:
            run = run + 1 if ch not in "aeiou" else 0
            if run >= 4:
                return True
    return False

def rule_based_intent(clean_text):
    if not clean_text:
        return None
    word_count = len(clean_text.split())
    if word_count > 6:
        return None
    for intent, patterns in RULE_INTENTS:
        for p in patterns:
            if re.search(rf"(?:^|\s){re.escape(p)}(?:$|\s)", clean_text):
                return intent
    return None

def conversational_reply(intent, clean_text, name):
    if intent == "greeting":
        if "salam" in clean_text:
            return pick_reply(SALAM_WITH_NAME, SALAM_WITHOUT_NAME, name, name_weight=0.7)
        return pick_reply(GREETING_WITH_NAME, GREETING_WITHOUT_NAME, name, name_weight=0.6)
    if intent == "gratitude":
        return pick_reply(GRATITUDE_WITH_NAME, GRATITUDE_WITHOUT_NAME, name, name_weight=0.55)
    if intent == "goodbye":
        # An important conversational moment -- always personalize when we have a name.
        return pick_reply(GOODBYE_WITH_NAME, GOODBYE_WITHOUT_NAME, name, name_weight=1.0)
    if intent == "small_talk":
        return pick_reply(SMALLTALK_WITH_NAME, SMALLTALK_WITHOUT_NAME, name, name_weight=0.5)
    if intent == "help":
        return random.choice(HELP_RESPONSES)
    if intent == "off_topic":
        return random.choice(OFFTOPIC_RESPONSES)
    return random.choice(UNCLEAR_RESPONSES)

def hallmark_followup_candidates(predicted, known_symptoms, already_asked):
    hall = HALLMARK.get(predicted, [])
    candidates = [s for s in hall if s not in known_symptoms and s not in already_asked]
    return candidates[:3]

def phrase_symptom_options(symptoms):
    names = [s.replace("_", " ") for s in symptoms]
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + f", or {names[-1]}"

def push_reply(content, kind="chat"):
    st.markdown(content, unsafe_allow_html=True)
    st.session_state.messages.append({"role": "assistant", "content": content, "kind": kind})

def session_welcome_text(name, kind):
    """The first bubble of a session. `kind` distinguishes a brand-new
    account, a returning login, and a fresh in-session restart, so the
    name lands at the right conversational moment without repeating the
    same phrasing every time."""
    if kind == "signup":
        return (f"Hi {name}! 👋 How are you feeling today?\n\n"
                 "Tell me what's bothering you in your own words — you don't need to know the medical term.\n\n"
                 "I'll analyse the symptoms you describe and provide a possible health condition along with "
                 "relevant information based on the system's trained models.")
    if kind == "login":
        return (f"Welcome back, {name}! How are you feeling today?\n\n"
                 "Tell me what's bothering you in your own words, and I'll take it from there.")
    return (f"Hi {name}! What would you like to tell me today?\n\n"
             "Describe your symptoms in your own words whenever you're ready.")

def hero_texts(name, kind):
    if kind == "signup":
        return f"Hi {name}! 👋 How are you feeling today?", HERO_SUB
    if kind == "login":
        return f"Welcome back, {name}!", HERO_SUB
    return f"Hi {name}!", "What would you like to tell me today? Describe your symptoms in your own words."

HERO_SUB = ("Describe your symptoms in your own words. I'll analyse them using NLP and a "
            "trained ML model, then share possible conditions and relevant medicine "
            "information to discuss with your doctor.")

def start_new_session(kind="new_session"):
    st.session_state.messages = [{"role": "assistant",
                                   "content": session_welcome_text(FIRST_NAME, kind),
                                   "kind": "chat"}]
    st.session_state.active_symptoms = []
    st.session_state.asked_hallmarks = set()
    st.session_state.awaiting_followup = False
    st.session_state.session_kind = kind

# ---------------------------------------------------------------- sidebar (product shell)
st.session_state.setdefault("page", "Consultation")
st.session_state.setdefault("recent_queries", [])

NAV_ITEMS = ["Consultation", "Data Hub", "Analytics", "Records"]

with st.sidebar:
    st.markdown(
        '<div class="sidebar-brand">'
        '<div class="mark">M</div>'
        '<div><div class="name">MediSense AI</div>'
        '<div class="role">Medicine Recommendation System</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="sidebar-status"><span class="dot"></span>Online · Ready to help</div>',
                unsafe_allow_html=True)

    st.markdown(
        f'<div class="profile-card">'
        f'<div class="pname">Hi, {FIRST_NAME}</div>'
        f'<div class="pemail">{CURRENT_USER["email"]}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="new-session-btn">', unsafe_allow_html=True)
    if st.button("+ New Session", key="new_session_btn", use_container_width=True):
        start_new_session(kind="new_session")
        st.session_state.page = "Consultation"
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section-label">Workspace</div>', unsafe_allow_html=True)
    for item in NAV_ITEMS:
        active = st.session_state.page == item
        st.markdown(f'<div class="{"nav-active" if active else ""}">', unsafe_allow_html=True)
        if st.button(item, key=f"nav_{item}", use_container_width=True):
            st.session_state.page = item
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

    if st.session_state.recent_queries:
        st.markdown('<div class="sidebar-section-label">Recent</div>', unsafe_allow_html=True)
        for q in st.session_state.recent_queries[-5:][::-1]:
            st.markdown(f'<div class="recent-item" title="{q}">{q}</div>', unsafe_allow_html=True)

    st.markdown('<hr class="sidebar-rule">', unsafe_allow_html=True)

    with st.expander("👤 Health Profile", expanded=False):
        history = st.multiselect("Past medical history", options=DISEASE_CLASSES,
                                  placeholder="Previously diagnosed conditions")
        conditions = st.multiselect("Current / existing conditions", options=DISEASE_CLASSES,
                                     placeholder="Existing conditions")
        prefs = st.multiselect("Preferences", options=list(PREFERENCE_RULES.keys()),
                                placeholder="Anything you want to avoid")
        top_n = st.slider("Medicines to display", 3, 12, 6)

    with st.expander("⚙️ Settings & model information", expanded=False):
        st.caption(f"Signed in as: {CURRENT_USER['full_name']}")
        st.caption(f"Biomedical NER: `{MODEL_NAME}`")
        st.caption("Disease classifier: trained Keras DNN")
        st.caption(f"Conditions covered: {len(DISEASE_CLASSES)}")
        st.caption(f"Symptoms supported: {len(SYMPTOM_COLUMNS)}")
        st.caption(f"Model accuracy: {A['metrics']['dl_test_accuracy']*100:.1f}%")
        if st.button("Load Transformer", use_container_width=True):
            try:
                with st.spinner("Downloading/loading Transformer for first use…"):
                    load_hf_transformer()
                st.success("Transformer loaded successfully.")
            except Exception as exc:
                st.error(str(exc))

    # Pinned to the bottom of the sidebar via the flex rule on the sidebar
    # container (see .logout-btn / sidebar flex CSS above) — this markup
    # must stay the last thing rendered inside `with st.sidebar:`.
    st.markdown('<div class="logout-btn sidebar-bottom-pin">', unsafe_allow_html=True)
    if st.button("Log out", key="logout_btn", use_container_width=True):
        do_logout()
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

page = st.session_state.page

# ================================================================ PAGE 1 — Consultation
if page == "Consultation":
    if "messages" not in st.session_state:
        start_new_session(kind=st.session_state.session_kind or "new_session")
    st.session_state.setdefault("active_symptoms", [])
    st.session_state.setdefault("asked_hallmarks", set())
    st.session_state.setdefault("awaiting_followup", False)

    is_landing = len(st.session_state.messages) == 1

    if is_landing:
        title, sub = hero_texts(FIRST_NAME, st.session_state.session_kind or "new_session")
        st.markdown(
            f'<div class="hero-wrap">'
            f'<div class="page-eyebrow" style="justify-content:center;"><span class="dot"></span>MEDISENSE AI · HEALTH ASSISTANCE</div>'
            f'<div class="hero-title">{title}</div>'
            f'<div class="hero-sub">{sub}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown('<div class="page-eyebrow"><span class="dot"></span>Medicine Recommendation System</div>',
                    unsafe_allow_html=True)
        st.markdown('<p class="page-title">Consultation</p>', unsafe_allow_html=True)
        st.markdown(f'<div class="disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)
        st.write("")
        for msg in st.session_state.messages[1:]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"], unsafe_allow_html=True)

    user_text = st.chat_input("Describe how you're feeling…")

    if user_text:
        st.session_state.recent_queries.append(user_text[:48] + ("…" if len(user_text) > 48 else ""))
        st.session_state.messages.append({"role": "user", "content": user_text, "kind": "chat"})
        st.rerun()

    if (st.session_state.messages and st.session_state.messages[-1]["role"] == "user"):
        last_user_text = st.session_state.messages[-1]["content"]
        clean = canonical_intent_text(last_user_text)
        intent = rule_based_intent(clean)

        with st.chat_message("assistant"):
            with st.spinner("Understanding your message…"):

                if intent in ("greeting", "gratitude", "goodbye", "small_talk", "help", "off_topic"):
                    push_reply(conversational_reply(intent, clean, FIRST_NAME), kind="chat")
                    if intent in ("greeting", "goodbye"):
                        st.session_state.active_symptoms = []
                        st.session_state.asked_hallmarks = set()
                        st.session_state.awaiting_followup = False

                elif is_probable_gibberish(clean):
                    push_reply(random.choice(GIBBERISH_RESPONSES), kind="chat")

                else:
                    tr = extract_symptoms_with_transformer(last_user_text)
                    lexical = extract_symptoms_lexical(last_user_text)
                    new_symptoms = list(dict.fromkeys(tr["symptoms"] + lexical))

                    if tr.get("error"):
                        with st.expander("🛠️ Debug info (developers only)", expanded=False):
                            st.caption(tr["error"])

                    if new_symptoms:
                        merged = list(dict.fromkeys(st.session_state.active_symptoms + new_symptoms))
                        st.session_state.active_symptoms = merged

                        res = recommend(merged, history, conditions, prefs)
                        if res is None:
                            push_reply(random.choice(UNCLEAR_RESPONSES), kind="chat")
                        else:
                            if tr["transformer_used"] and tr["matches"]:
                                with st.expander("🧠 Transformer understanding", expanded=False):
                                    st.write("Biomedical entities detected:")
                                    st.dataframe(pd.DataFrame(tr["entities"]),
                                                 use_container_width=True, hide_index=True)
                                    st.write("Mapped entities → project symptoms:")
                                    st.dataframe(pd.DataFrame(tr["matches"]),
                                                 use_container_width=True, hide_index=True)
                            elif tr["error"]:
                                st.caption("Transformer unavailable on this run; lexical symptom matching was used as fallback.")

                            reply = format_chat_reply(res, merged, top_n)

                            if not st.session_state.awaiting_followup:
                                candidates = hallmark_followup_candidates(
                                    res["predicted"], merged, st.session_state.asked_hallmarks)
                                if candidates:
                                    reply += (
                                        f"\n\nOne more thing — how long has this been going on, "
                                        f"and have you also noticed {phrase_symptom_options(candidates)}?"
                                    )
                                    st.session_state.asked_hallmarks |= set(candidates)
                                    st.session_state.awaiting_followup = True

                            push_reply(reply, kind="medical")

                            with st.expander("See model details", expanded=False):
                                c1, c2, c3 = st.columns(3)
                                c1.metric("Confidence", f"{res['confidence']:.1f}%")
                                c2.metric("Symptoms recognised", len(res["matched"]))
                                c3.metric("Severity", f"{res['severity']} / 7")
                                st.progress(min(res["confidence"] / 100, 1.0),
                                            text=f"DNN confidence {res['confidence']:.1f}%")
                                st.markdown("**Alternative conditions**")
                                st.dataframe(
                                    pd.DataFrame(res["differentials"])
                                    .rename(columns={"disease": "Condition", "confidence": "Confidence (%)"}),
                                    hide_index=True, use_container_width=True,
                                )

                    else:
                        if st.session_state.active_symptoms and st.session_state.awaiting_followup:
                            res = recommend(st.session_state.active_symptoms, history, conditions, prefs)
                            ack = random.choice(CONTINUATION_ACK)
                            if res is not None:
                                ack += (
                                    f" Based on everything you've told me so far, "
                                    f"**{res['predicted']}** still looks like the closest match "
                                    f"(**{res['confidence']:.1f}%** confidence)."
                                )
                                st.session_state.awaiting_followup = False
                                push_reply(ack, kind="medical")
                            else:
                                push_reply(ack, kind="chat")
                        else:
                            push_reply(random.choice(UNCLEAR_RESPONSES), kind="chat")
        st.rerun()

# ================================================================ PAGE 2 — Data Hub
elif page == "Data Hub":
    st.markdown('<div class="page-eyebrow"><span class="dot"></span>Medicine Recommendation System</div>',
                unsafe_allow_html=True)
    st.markdown('<p class="page-title">Data Hub</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-sub">The cleaned, pre-processed dataset used to train the '
                'recommendation models.</p>', unsafe_allow_html=True)

    df = load_dataset()
    m = A["metrics"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Records", m["n_records"])
    k2.metric("Symptom features", m["n_features"])
    k3.metric("Disease classes", m["n_classes"])
    k4.metric("Train / Test", f"{m['train_size']} / {m['test_size']}")

    st.markdown("#### Sample records")
    sym_cols = [c for c in df.columns
                if c not in ("prognosis", "disease_key", "symptom_count", "severity_score")]
    preview = pd.DataFrame({
        "Disease": df["prognosis"],
        "Symptoms present": [", ".join(c.replace("_", " ") for c in sym_cols if r[c] == 1)
                              for _, r in df.iterrows()],
        "Symptom count": df["symptom_count"],
        "Severity score": df["severity_score"],
    })
    st.dataframe(preview.head(50), use_container_width=True, hide_index=True)

    st.markdown("#### Records per disease class")
    st.bar_chart(df["prognosis"].value_counts())

    st.markdown("#### 20 most frequent symptoms")
    freq = df[sym_cols].sum().sort_values(ascending=False).head(20)
    freq.index = [i.replace("_", " ").title() for i in freq.index]
    st.bar_chart(freq)

    with st.expander("Show the raw encoded matrix (first 20 rows)"):
        st.dataframe(df.head(20), use_container_width=True)

# ================================================================ PAGE 3 — Analytics
elif page == "Analytics":
    st.markdown('<div class="page-eyebrow"><span class="dot"></span>Medicine Recommendation System</div>',
                unsafe_allow_html=True)
    st.markdown('<p class="page-title">Analytics</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-sub">Model evaluation results.</p>', unsafe_allow_html=True)
    m = A["metrics"]

    c1, c2, c3 = st.columns(3)
    c1.metric("Best model", m["best_model"])
    c2.metric("Test accuracy", f"{m['dl_test_accuracy']*100:.2f}%")
    c3.metric("Epochs trained", m["epochs_trained"])

    st.markdown("#### Model leaderboard")
    lb = pd.DataFrame(m["leaderboard"])
    num = [c for c in lb.columns if c != "Model"]
    for c in num:
        lb[c] = pd.to_numeric(lb[c], errors="coerce")
    st.dataframe(lb.round(4), use_container_width=True, hide_index=True)

    st.markdown("#### Deep-learning training history")
    hist = pd.DataFrame(m["history"])
    cc1, cc2 = st.columns(2)
    with cc1:
        st.caption("Accuracy per epoch")
        st.line_chart(hist[[c for c in hist.columns if "accuracy" in c]])
    with cc2:
        st.caption("Loss per epoch")
        st.line_chart(hist[[c for c in hist.columns if c.endswith("loss")]])

    for img, cap in [("confusion_matrix.png", "Confusion matrix (test set)"),
                      ("dataset_overview.png", "Dataset visual summary")]:
        p = os.path.join(MODEL_DIR, img)
        if os.path.exists(p):
            st.markdown(f"#### {cap}")
            st.image(p, use_container_width=True)

    st.markdown("#### Per-class classification report")
    rep = pd.DataFrame(m["classification_report"]).T
    st.dataframe(rep.round(3), use_container_width=True)

# ================================================================ PAGE 4 — Records
else:
    st.markdown('<div class="page-eyebrow"><span class="dot"></span>Medicine Recommendation System</div>',
                unsafe_allow_html=True)
    st.markdown('<p class="page-title">Records</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-sub">Project information and how the system works.</p>', unsafe_allow_html=True)

    st.markdown("""
**Medicine Recommendation System**

| | |
|---|---|
| **Course** | CS619 Final Project, Spring 2026 |
| **Domain** | Machine Learning, Deep Learning, Web Application |
| **Supervisor** | Dr. Mushtaq Hussain |
| **Student** | Kiran — BC230206961 |

**How it works**

1. The user creates an account or signs in; MediSense retrieves their first name for the session.
2. The user describes symptoms in natural language through the consultation screen.
3. A pretrained Hugging Face biomedical Transformer performs biomedical named-entity recognition and extracts relevant entities.
4. Recognised symptom entities are mapped to the project's existing binary symptom features.
5. A Keras deep neural network outputs a probability distribution over the disease classes.
6. The top-3 candidate conditions are pulled from the knowledge base and their medicines are
   scored by `P(disease) × position weight`, then aggregated and normalised into a ranked list.
7. Each medicine is cross-checked against the patient's history, existing conditions and
   stated preferences, and any conflict is flagged.
8. The prediction is explained by matching the entered symptoms against the hallmark symptoms
   of the predicted condition.

**Technology stack** — Python, Pandas, NumPy, Scikit-learn, TensorFlow/Keras, Hugging Face Transformers,
PyTorch (Transformer backend), Matplotlib/Seaborn, Streamlit, SQLite, Jupyter Notebook.

**Hugging Face Transformer** — `d4data/biomedical-ner-all` (DistilBERT-based biomedical NER model).

**Dataset** — [Medicine Recommendation System Dataset (Kaggle)](https://www.kaggle.com/datasets/noorsaeed/medicine-recommendation-system-dataset)
    """)
    st.markdown(f'<div class="disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)