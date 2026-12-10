"""Local browser QA only: the real "What's new" routes, including the counts, on a throwaway database.

    docker run --rm -d --name announcements_qa_db -e POSTGRES_PASSWORD=sqltest -p 127.0.0.1:55432:5432 postgres:16-alpine
    set MOBIANS_ANNOUNCEMENT_TEST_DSN=postgresql://postgres:sqltest@127.0.0.1:55432/postgres
    python tests/serve_announcements_preview.py [--port=8002] [--no-events]

`--no-events` leaves out migration 077, to see the admin screen as it is before that migration is applied.
The database is emptied and seeded on start. Never point the DSN at a real database; never deploy this app.

Sign in in the browser (devtools console on the site), then reload:
    admin:  localStorage.setItem('authToken', 'announcements-qa-admin');
            localStorage.setItem('userData', JSON.stringify({user_id: '11111111-1111-4111-8111-111111111111',
              token: 'announcements-qa-admin', username: 'qa-admin', display_name: 'QA admin', credits: 1000,
              has_required_role: true}))
    user:   the same with 'announcements-qa-user', user_id '22222222-2222-4222-8222-222222222222', no has_required_role.
"""
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

import psycopg
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from announcements import register_announcement_routes

DSN = os.environ.get("MOBIANS_ANNOUNCEMENT_TEST_DSN", "")
if "127.0.0.1:55432" not in DSN and "localhost:55432" not in DSN:
    raise RuntimeError("Set MOBIANS_ANNOUNCEMENT_TEST_DSN to the throwaway database on 127.0.0.1:55432")
PORT = int(next((arg.split("=", 1)[1] for arg in sys.argv if arg.startswith("--port=")), "8002"))
WITH_EVENTS = "--no-events" not in sys.argv

ADMIN = {"user_id": "11111111-1111-4111-8111-111111111111", "username": "qa-admin"}
USER = {"user_id": "22222222-2222-4222-8222-222222222222", "username": "qa-user"}
TOKENS = {"announcements-qa-admin": ADMIN, "announcements-qa-user": USER}


def seed() -> None:
    migrations = ["066_announcements.sql", "071_announcement_html.sql", "072_announcement_images.sql"]
    if WITH_EVENTS:
        migrations.append("077_announcement_events.sql")
    with psycopg.connect(DSN, autocommit=True) as conn:
        conn.execute("DROP SCHEMA public CASCADE; CREATE SCHEMA public;")
        conn.execute("CREATE TABLE users (id UUID PRIMARY KEY)")
        conn.execute("CREATE TABLE push_subscriptions (id BIGSERIAL PRIMARY KEY, notify_news BOOLEAN NOT NULL DEFAULT FALSE, last_news_id BIGINT)")
        conn.execute("INSERT INTO users VALUES (%s), (%s)", (ADMIN["user_id"], USER["user_id"]))
        conn.execute("INSERT INTO push_subscriptions (notify_news) VALUES (TRUE), (TRUE), (FALSE)")
        for name in migrations:
            conn.execute((BACKEND / "migrations" / name).read_text(encoding="utf-8"))
        long_body = "\n".join(f"Line {n} of an older post." for n in range(1, 40))
        conn.execute("""
            INSERT INTO announcements (title, body, link_url, link_label, status, published_at, send_push) VALUES
              ('Older news', %s, NULL, NULL, 'published', NOW() - INTERVAL '9 days', FALSE),
              ('Big update time!', 'H3 Image edits, a new edit UI and Wulver.', '/edit', 'Try the editor', 'published', NOW() - INTERVAL '1 hour', TRUE),
              ('Next week (draft)', 'Not out yet.', NULL, NULL, 'draft', NULL, FALSE)
        """, (long_body,))


@asynccontextmanager
async def db_connection(label):
    async with await psycopg.AsyncConnection.connect(DSN) as conn:
        yield conn


async def current_user(authorization: str = Header(default="")):
    return TOKENS.get(authorization.removeprefix("Bearer "))


async def admin(authorization: str = Header(default="")):
    if TOKENS.get(authorization.removeprefix("Bearer ")) is not ADMIN:
        raise HTTPException(403, "Admin access denied")
    return ADMIN


seed()
app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:4201", "http://127.0.0.1:4201"],
                   allow_methods=["*"], allow_headers=["*"])
register_announcement_routes(app, db_connection=db_connection, require_admin_dep=admin,
                             site_url="http://localhost:4201", get_current_user_dep=current_user)


# Just enough of the rest of the API for the page to settle.
@app.get("/user/me")
async def me(authorization: str = Header(default="")):
    user = TOKENS.get(authorization.removeprefix("Bearer "))
    if not user:
        raise HTTPException(401, "Sign in")
    return {"status": "success", "user": {**user, "credits": 1000, "is_banned": False}}


@app.get("/user/credits")
async def credits(): return {"status": "success", "credits": 1000, "can_claim_daily_bonus": False, "daily_bonus_streak": 0}


@app.get("/models")
async def models():
    return {"default_model": "novaMobianXL_v20", "models": [dict(
        model_id="novaMobianXL_v20", display_name="Nova Mobian XL", base_model="Illustrious", default_cfg=4, credit_cost=15,
        lora_credit_cost=5, supports_sdxl_resolution=True, supports_regional_prompting=True, supports_upscale=True,
        is_active=True, is_default=True, display_order=0)]}


@app.get("/get_loras/")
@app.get("/lora/preferences")
@app.get("/regional-presets")
@app.get("/history/sync/tags")
async def empty(): return []


@app.get("/video/jobs")
async def jobs(): return {"jobs": []}


if __name__ == "__main__":
    import asyncio
    import uvicorn
    # psycopg's async mode cannot use Windows' default (Proactor) event loop.
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=PORT, loop="none"))
    asyncio.run(server.serve(), loop_factory=asyncio.SelectorEventLoop)
