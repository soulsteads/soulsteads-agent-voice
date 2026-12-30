"""Native LiveKit RTC participant. Only subscribe to the chosen caller's mic."""

import asyncio
import logging

from livekit import rtc

from .audio import INPUT_RATE, OUTPUT_RATE
from .engine import Engine
from .realtime import Session, Turn

MIC = rtc.TrackSource.SOURCE_MICROPHONE


class RoomOutput:
    def __init__(self, source: rtc.AudioSource):
        self.source = source

    async def event(self, kind, **data):
        if kind == "error":
            logging.getLogger(__name__).warning("LiveKit voice turn failed: %s", data["message"])

    async def play(self, pcm):
        size = OUTPUT_RATE * 2 // 50
        for i in range(0, len(pcm), size):
            chunk = pcm[i : i + size]
            frame = rtc.AudioFrame(chunk, OUTPUT_RATE, 1, len(chunk) // 2)
            await self.source.capture_frame(frame)
        await self.source.wait_for_playout()

    async def clear(self):
        self.source.clear_queue()


async def join(engine: Engine, turn: Turn, caller: str, url: str, token: str):
    turn.connect(engine)  # Validate before joining the room.
    room = rtc.Room()
    source = rtc.AudioSource(OUTPUT_RATE, 1, queue_size_ms=100)
    output = RoomOutput(source)
    disconnected = asyncio.Event()
    active = None

    async def listen(track):
        session = Session(engine, turn, output)
        stream = rtc.AudioStream(track, sample_rate=INPUT_RATE, num_channels=1, frame_size_ms=20)
        try:
            async for packet in stream:
                await session.feed(bytes(packet.frame.data))
        finally:
            await output.clear()
            await stream.aclose()
            await session.close()

    @room.on("disconnected")
    def on_disconnect(*args):
        disconnected.set()

    @room.on("track_published")
    def subscribe(publication, participant):
        if participant.identity == caller and publication.source == MIC:
            publication.set_subscribed(True)

    @room.on("track_subscribed")
    def subscribed(track, publication, participant):
        nonlocal active
        if participant.identity == caller and publication.source == MIC:
            if active and not active.done():
                active.cancel()
            active = asyncio.create_task(listen(track))

    try:
        await room.connect(url, token, options=rtc.RoomOptions(auto_subscribe=False))
        track = rtc.LocalAudioTrack.create_audio_track("agent-voice", source)
        await room.local_participant.publish_track(track, rtc.TrackPublishOptions(source=MIC))
        for participant in room.remote_participants.values():
            for publication in participant.track_publications.values():
                subscribe(publication, participant)
        await disconnected.wait()
    finally:
        if active:
            active.cancel()
            await asyncio.gather(active, return_exceptions=True)
        await room.disconnect()
        await source.aclose()
