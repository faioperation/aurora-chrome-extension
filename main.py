"""
AI Meeting Assistant — FastAPI Backend
"""

from dotenv import load_dotenv
load_dotenv()

import json
from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from agent.graph import MeetingAssistantGraph
from stt.deepgram_client import DeepgramSTTClient


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("  Meeting Assistant backend starting …")
    yield
    print("  Meeting Assistant backend shutting down")


app = FastAPI(title="Aurora", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class MeetingSession:
    def __init__(self, ws: WebSocket) -> None:
        self.ws         = ws
        self.graph      = MeetingAssistantGraph()
        self.stt        = DeepgramSTTClient()
        self.alive      = False
        self.user_id    = None
        self.session_id = None

    async def start(self) -> None:
        self.alive = True
        await self.stt.connect(self._on_transcript)
        await self._send({"type": "status", "message": "Listening …"})

    async def stop(self) -> None:
        if not self.alive:
            return
        self.alive = False
        await self.stt.disconnect()
        await self._send({"type": "status", "message": "Session ended"})

    async def ingest_audio(self, chunk: bytes) -> None:
        if self.alive:
            await self.stt.send_audio(chunk)

    async def _on_transcript(self, text: str, is_final: bool) -> None:
        await self._send({"type": "transcript", "text": text, "is_final": is_final})

        if not is_final:
            return

        try:
            result = await self.graph.process(text)
            if result:
                await self._send({"type": "agent_response", "data": result})
        except Exception as exc:
            print(f"[Session] Agent error: {exc}")
            await self._send({"type": "error", "message": str(exc)})

    async def handle_control(self, payload: dict) -> None:
        action = payload.get("action")
        if action == "init":
            self.user_id    = payload.get("userId")
            self.session_id = payload.get("sessionId")
            print(f"[Session] Identified — user={self.user_id} session={self.session_id}")
        elif action == "stop":
            await self.stop()
        elif action == "summary":
            await self._send({"type": "summary", "data": self.graph.meeting_summary})

    async def _send(self, data: dict) -> None:
        try:
            await self.ws.send_json(data)
        except Exception:
            pass


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    session = MeetingSession(ws)

    try:
        await session.start()

        while True:
            msg = await ws.receive()

            if msg["type"] == "websocket.disconnect":
                break

            if msg["type"] != "websocket.receive":
                continue

            if msg.get("bytes"):
                await session.ingest_audio(msg["bytes"])

            elif msg.get("text"):
                try:
                    payload = json.loads(msg["text"])
                    await session.handle_control(payload)
                    if payload.get("action") == "stop":
                        break
                except json.JSONDecodeError:
                    pass

    except WebSocketDisconnect:
        print(f"[WS] Client disconnected — user={session.user_id}")
    except Exception as exc:
        print(f"[WS] Unexpected error: {exc}")
        try:
            await ws.send_json({"type": "error", "message": str(exc)})
        except Exception:
            pass
    finally:
        await session.stop()


# ── Public routes ────────────────────────────────────────────────────────────

@app.get("/")
async def root() -> dict:
    """Landing route — confirms the server is alive and lists endpoints."""
    return {
        "service":   "Aurora — AI Meeting Assistant",
        "version":   "1.0.0",
        "status":    "running",
        "endpoints": {
            "health":    "/health",
            "websocket": "/ws",
            "docs":      "/docs",
        },
    }


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "service": "Aurora is Okay"}
