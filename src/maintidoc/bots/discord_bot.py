"""Client Discord léger connecté à l'API FastAPI MaintiDoc (Étape 7).

Configuration via variables d'environnement :
- DISCORD_BOT_TOKEN : jeton du bot Discord
- MAINTIDOC_API_URL : URL du backend FastAPI (défaut: http://127.0.0.1:8000)
"""
from __future__ import annotations

import os

from dotenv import load_dotenv

from maintidoc.bots.telegram_bot import MaintiDocBotClient

load_dotenv()


def run_discord_bot() -> None:
    token = os.environ.get("DISCORD_BOT_TOKEN", "").strip()
    if not token:
        raise SystemExit("Définissez DISCORD_BOT_TOKEN dans .env pour démarrer le bot Discord.")

    import discord

    intents = discord.Intents.default()
    intents.message_content = True
    client = discord.Client(intents=intents)
    api = MaintiDocBotClient()

    @client.event
    async def on_message(message: discord.Message) -> None:
        if message.author == client.user:
            return
        if not message.content.startswith("!maintidoc"):
            return
        question = message.content[len("!maintidoc") :].strip()
        img_bytes = await message.attachments[0].read() if message.attachments else None
        data = api.ask(question, image_bytes=img_bytes)
        resp = data.get("response") or {}
        cits = ", ".join(f"{c['document_id']} p.{c['page']}" for c in resp.get("citations", []))
        reply = f"**MaintiDoc** (`{resp.get('status')}`)\n{resp.get('answer', '')}"
        if cits:
            reply += f"\n\nSources : {cits}"
        await message.channel.send(reply[:1950])

    client.run(token)


if __name__ == "__main__":
    run_discord_bot()
