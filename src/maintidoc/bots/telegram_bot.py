"""Client Telegram léger connecté à l'API FastAPI MaintiDoc (Étape 7).

Configuration via variables d'environnement :
- TELEGRAM_BOT_TOKEN : jeton BotFather
- MAINTIDOC_API_URL  : URL du backend FastAPI (défaut: http://127.0.0.1:8000)
"""
from __future__ import annotations

import base64
import logging
import os
from typing import Any

import httpx
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)


class MaintiDocBotClient:
    """Client HTTP vers FastAPI gérant l'authentification Bearer et l'approbation HITL."""

    def __init__(self, api_url: str | None = None, demo_user: str = "tech_n2") -> None:
        self.api_url = (api_url or os.environ.get("MAINTIDOC_API_URL", "http://127.0.0.1:8000")).rstrip("/")
        self.demo_user = demo_user
        self._token: str | None = None

    def _headers(self) -> dict[str, str]:
        if not self._token:
            resp = httpx.post(
                f"{self.api_url}/auth/login",
                json={"user_id": self.demo_user},
                timeout=15,
            )
            resp.raise_for_status()
            self._token = resp.json()["access_token"]
        return {"Authorization": f"Bearer {self._token}"}

    def ask(self, question: str, image_bytes: bytes | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"question": question, "use_ollama": True}
        if image_bytes:
            payload["image_base64"] = base64.b64encode(image_bytes).decode("ascii")
        resp = httpx.post(
            f"{self.api_url}/api/v1/query",
            json=payload,
            headers=self._headers(),
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()

    def approve_ticket(self, draft: dict[str, Any]) -> dict[str, Any]:
        resp = httpx.post(
            f"{self.api_url}/api/v1/tickets/approve",
            json={
                "equipment_id": draft["equipment_id"],
                "title": draft["title"],
                "description": draft["description"],
                "approval_token": draft["approval_token"],
                "idempotency_key": draft["idempotency_key"],
            },
            headers=self._headers(),
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()


def run_telegram_bot() -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise SystemExit("Définissez TELEGRAM_BOT_TOKEN dans .env pour démarrer le bot Telegram.")

    from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
    from telegram.ext import ApplicationBuilder, CallbackQueryHandler, ContextTypes, MessageHandler, filters

    api = MaintiDocBotClient()
    pending_drafts: dict[str, dict[str, Any]] = {}

    async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.message:
            return
        question = update.message.caption or update.message.text or ""
        img_bytes = None
        if update.message.photo:
            tg_file = await update.message.photo[-1].get_file()
            img_bytes = bytes(await tg_file.download_as_bytearray())

        data = api.ask(question, image_bytes=img_bytes)
        resp = data.get("response") or {}
        cits = ", ".join(f"{c['document_id']} p.{c['page']} ({c['element_id']})" for c in resp.get("citations", []))
        msg = f"🛠️ *MaintiDoc* (`{resp.get('status')}`)\n\n{resp.get('answer', '')}"
        if cits:
            msg += f"\n\n📚 *Sources vérifiées :* {cits}"

        draft = data.get("ticket_draft")
        if draft:
            pending_drafts[draft["draft_id"]] = draft
            kb = InlineKeyboardMarkup(
                [[InlineKeyboardButton("✅ Approuver et créer le ticket", callback_data=f"approve:{draft['draft_id']}")]]
            )
            msg += f"\n\n🎫 *Brouillon prêt ({draft['equipment_id']})* : {draft['title']}"
            await update.message.reply_text(msg[:4000], reply_markup=kb)
        else:
            await update.message.reply_text(msg[:4000])

    async def handle_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        q = update.callback_query
        if not q or not q.data:
            return
        await q.answer()
        if q.data.startswith("approve:"):
            draft_id = q.data.split(":", 1)[1]
            draft = pending_drafts.get(draft_id)
            if not draft:
                await q.edit_message_text("Brouillon expiré ou introuvable.")
                return
            res = api.approve_ticket(draft)
            await q.edit_message_text(f"✅ {res.get('message', 'Ticket créé')}")

    app = ApplicationBuilder().token(token).build()
    app.add_handler(MessageHandler(filters.TEXT | filters.PHOTO, handle_message))
    app.add_handler(CallbackQueryHandler(handle_callback))
    logger.info("Bot Telegram MaintiDoc démarré.")
    app.run_polling()


if __name__ == "__main__":
    run_telegram_bot()
