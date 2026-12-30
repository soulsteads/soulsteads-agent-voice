"""One agent conversation per HTTP turn, WebSocket, or LiveKit microphone."""

import asyncio
import logging
import os
from contextlib import AsyncExitStack, suppress
from uuid import uuid4

import acp
import httpx

from .audio import VoiceError
from .config import A2A, ACP, auth


class Client(acp.Client):
    def __init__(self):
        self.parts = []
        self.session_id = None

    async def session_update(self, session_id, update, **kwargs):
        if (
            session_id == self.session_id
            and isinstance(update, acp.schema.AgentMessageChunk)
            and isinstance(update.content, acp.schema.TextContentBlock)
        ):
            self.parts.append(update.content.text)

    async def request_permission(self, **kwargs):
        return acp.RequestPermissionResponse(outcome=acp.schema.DeniedOutcome())


class Conversation:
    def __init__(self, spec: ACP | A2A):
        self.spec = spec
        self.stack = AsyncExitStack()
        self.connection = None
        self.context = None
        self.lock = asyncio.Lock()

    async def close(self):
        await self.stack.aclose()
        self.connection = None

    async def ask(self, text: str) -> str:
        if not text.strip():
            raise VoiceError("No speech recognized")
        try:
            async with self.lock, asyncio.timeout(120):
                if isinstance(self.spec, ACP):
                    reply = await self._acp(self.spec, text)
                else:
                    reply = await self._a2a(self.spec, text)
                if not reply.strip():
                    raise VoiceError("Agent returned no text", 502)
                return reply.strip()
        except VoiceError:
            raise
        except TimeoutError as exc:
            raise VoiceError("Agent timed out", 504) from exc
        except Exception as exc:
            logging.getLogger(__name__).exception("Agent call failed")
            raise VoiceError("Agent call failed", 502) from exc

    async def _acp(self, spec, text):
        try:
            if self.connection is None:
                self.client = Client()
                cwd = str(spec.cwd.resolve())
                environment = {key: os.getenv(key) for key in spec.pass_env}
                if not all(environment.values()):
                    raise VoiceError("Missing configured ACP environment variable", 503)
                conn, _ = await self.stack.enter_async_context(
                    acp.spawn_agent_process(self.client, *spec.command, cwd=cwd, env=environment)
                )
                await conn.initialize(
                    protocol_version=acp.PROTOCOL_VERSION,
                    client_capabilities=acp.schema.ClientCapabilities(
                        session=acp.schema.ClientSessionCapabilities(
                            config_options=acp.schema.SessionConfigOptionsCapabilities()
                        )
                    ),
                )
                session = await conn.new_session(cwd=cwd, mcp_servers=[])
                self.client.session_id = session.session_id
                self.connection = conn
            self.client.parts.clear()
            await self.connection.prompt(
                session_id=self.client.session_id, prompt=[acp.schema.TextContentBlock(text=text)]
            )
            return "".join(self.client.parts)
        except (Exception, asyncio.CancelledError):
            # Discard this process so late updates cannot enter the next response.
            if self.connection:
                with suppress(Exception):
                    async with asyncio.timeout(1):
                        await self.connection.cancel(session_id=self.client.session_id)
            await self.close()
            raise

    async def _a2a(self, spec, text):
        legacy = spec.version == "0.3"
        headers = auth(spec.token_env)
        message = {"messageId": str(uuid4()), "role": "ROLE_USER", "parts": [{"text": text}]}
        if self.context:
            message["contextId"] = self.context
        if legacy:
            message.update(kind="message", role="user")
            message["parts"][0]["kind"] = "text"
        else:
            headers["A2A-Version"] = "1.0"
        request = {
            "jsonrpc": "2.0",
            "id": str(uuid4()),
            "method": "message/send" if legacy else "SendMessage",
            "params": {
                "message": message,
                "configuration": {"blocking": True} if legacy else {"returnImmediately": False},
            },
        }
        async with httpx.AsyncClient(trust_env=False, timeout=120) as client:
            response = await client.post(str(spec.url), headers=headers, json=request)
            response.raise_for_status()
            rpc = response.json()
        if rpc.get("id") != request["id"] or "error" in rpc:
            raise VoiceError("Invalid or unsuccessful agent response", 502)
        result = rpc["result"]
        item = result if legacy else result.get("message") or result["task"]
        self.context = item.get("contextId", self.context)
        status = item.get("status", {})
        if status and status.get("state") not in (
            "completed",
            "input-required",
            "TASK_STATE_COMPLETED",
            "TASK_STATE_INPUT_REQUIRED",
        ):
            raise VoiceError("Agent did not complete the request", 502)
        outputs = item.get("artifacts") or [status.get("message") or item]
        return "\n".join(
            p["text"]
            for output in outputs
            for p in output.get("parts", [])
            if isinstance(p.get("text"), str)
        )
