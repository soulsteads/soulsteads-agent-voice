//! LiveKit participant. Only the selected caller's microphone is subscribed.
use super::*;
use futures_util::StreamExt;
use livekit::{
    prelude::*,
    webrtc::{
        audio_source::{AudioSourceOptions, native::NativeAudioSource},
        audio_stream::native::NativeAudioStream,
        prelude::AudioFrame,
    },
};
use realtime::{Output, Session, Turn};

pub async fn join(app: App, turn: Turn, caller: String) -> Result<()> {
    let mut session = Session::new(app.clone(), turn.clone())?;
    let url = std::env::var("LIVEKIT_URL")?;
    let token = std::env::var("LIVEKIT_TOKEN")?;
    ensure!(
        !caller.is_empty() && !url.is_empty() && !token.is_empty(),
        "Set caller, LIVEKIT_URL and LIVEKIT_TOKEN"
    );
    let mut options = RoomOptions::default();
    options.auto_subscribe = false;
    let (room, mut events) = Room::connect(&url, &token, options).await?;
    let source = NativeAudioSource::new(AudioSourceOptions::default(), 24000, 1, 100);
    let track = LocalAudioTrack::create_audio_track(
        "soulsteads-voice",
        RtcAudioSource::Native(source.clone()),
    );
    room.local_participant()
        .publish_track(
            LocalTrack::Audio(track),
            TrackPublishOptions {
                source: TrackSource::Microphone,
                ..Default::default()
            },
        )
        .await?;
    let wanted = |p: &RemoteParticipant, t: &RemoteTrackPublication| {
        p.identity().as_str() == caller && t.source() == TrackSource::Microphone
    };
    for p in room.remote_participants().values() {
        for t in p.track_publications().values() {
            if wanted(p, t) {
                t.set_subscribed(true);
            }
        }
    }
    let mut active: Option<TrackSid> = None;
    let mut stream: Option<NativeAudioStream> = None;
    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => break,
            event = events.recv() => match event {
                Some(RoomEvent::TrackPublished { publication, participant })
                    if wanted(&participant, &publication) => publication.set_subscribed(true),
                Some(RoomEvent::TrackSubscribed {
                    publication, participant, track: RemoteTrack::Audio(audio),
                }) if wanted(&participant, &publication) => {
                    source.clear_buffer();
                    session = Session::new(app.clone(), turn.clone())?;
                    active = Some(publication.sid());
                    stream = Some(NativeAudioStream::new(audio.rtc_track(), 16000, 1));
                }
                Some(RoomEvent::TrackUnsubscribed { publication, .. })
                    if active.as_ref() == Some(&publication.sid()) => {
                    source.clear_buffer();
                    active = None;
                    stream = None;
                    session = Session::new(app.clone(), turn.clone())?;
                }
                None | Some(RoomEvent::Disconnected { .. }) => break,
                _ => {}
            },
            input = async { stream.as_mut().unwrap().next().await }, if stream.is_some() => {
                if let Some(frame) = input {
                    for event in session.feed(&frame.data) {
                        if matches!(event, Output::Clear) {
                            source.clear_buffer();
                        }
                    }
                } else {
                    stream = None;
                    active = None;
                    source.clear_buffer();
                    session = Session::new(app.clone(), turn.clone())?;
                }
            },
            output = session.next() => match output {
                Output::Audio(data) => {
                    // LiveKit uses fixed 20 ms frames. Zero pad the end of a phrase.
                    let mut frame = AudioFrame::new(24000, 1, 480);
                    for (sample, bytes) in frame.data.to_mut().iter_mut().zip(data.as_chunks::<2>().0) {
                        *sample = i16::from_le_bytes(*bytes);
                    }
                    source.capture_frame(&frame).await?;
                }
                Output::Clear => source.clear_buffer(),
                Output::Event(value) if value["type"] == "error" => {
                    eprintln!("Voice turn failed: {}", value["message"]);
                }
                _ => {}
            }
        }
    }
    source.clear_buffer();
    room.close().await?;
    Ok(())
}
