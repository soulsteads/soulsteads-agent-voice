//! Offline documentation. Serve the schema without asking a third party to render it.
use super::*;
pub async fn schema() -> Json<Value> {
    let string = json!({"type":"string"});
    let file = json!({"type":"string","format":"binary"});
    let formats = json!({"type":"string","enum":["mp3","wav","pcm","flac","opus","aac"]});
    let speed = json!({"type":"number","minimum":0.25,"maximum":4.0,"default":1});
    let vad = json!({"type":"string","description":"JSON object overriding the server VAD settings for this upload. Implies vad_filter=true.","example":"{\"onset_ms\":80,\"silence_ms\":400}"});
    let transcription = json!({"type":"object","required":["file"],"properties":{
        "file":file,"model":string,"language":string,"prompt":string,
        "temperature":{"type":"number","minimum":0,"maximum":1},
        "timestamp_granularities[]":{"type":"array","items":{"enum":["word","segment"]},"description":"Repeat for both levels. Requires verbose_json and a model with timestamps."},
        "diarization":{"type":"boolean","description":"Speaker labels from a configured NeMo-Speech server. Requires timed output."},
        "vad":vad,"vad_filter":{"type":"boolean","default":false},"response_format":{"type":"string","enum":["json","text","verbose_json","srt","vtt"]}}});
    let speech = json!({"type":"object","required":["input"],"properties":{
        "input":{"type":"string","minLength":1,"maxLength":4096},"model":string,"voice":string,
        "instructions":string,"speed":speed,"response_format":formats,"stream_format":{"enum":["audio"]}}});
    let turn = json!({"type":"object","required":["file","agent"],"properties":{
        "file":file,"agent":string,"vad":vad,"vad_filter":{"type":"boolean"},"stt_model":string,"tts_model":string,
        "language":string,"voice":string,"speed":speed,"response_format":formats}});
    let transcript = json!({"description":"Transcript","content":{
        "application/json":{"schema":{"type":"object","properties":{"text":string}}},
        "text/plain":{"schema":string},"text/vtt":{"schema":string},"application/x-subrip":{"schema":string}}});
    let audio = json!({"description":"Encoded audio","content":{"audio/*":{"schema":file}}});
    let mut paths = json!({
        "/v1/models":{"get":{"summary":"List installed and configured models","responses":{"200":{"description":"Model list"}}}},
        "/v1/audio/transcriptions/stream":{"get":{"summary":"Stream mono 16 kHz PCM16 to Nemotron, receive partial text and send commit to finish. Set timestamps to true for final words and segments","responses":{"101":{"description":"Switching protocols"}}}},
        "/v1/voice/realtime":{"get":{"summary":"Upgrade to a PCM16 WebSocket session","responses":{"101":{"description":"Switching protocols"}}}}
    });
    for (route, summary, mime, body, response) in [
        (
            "audio/transcriptions",
            "Transcribe audio",
            "multipart/form-data",
            transcription,
            transcript,
        ),
        (
            "audio/speech",
            "Generate speech. Phonon, Pocket TTS and VibeVoice Realtime stream 24 kHz mono PCM16 with response_format=pcm.",
            "application/json",
            speech,
            audio.clone(),
        ),
        (
            "voice/turns",
            "Ask a configured agent",
            "multipart/form-data",
            turn,
            audio,
        ),
    ] {
        paths[format!("/v1/{route}")] = json!({"post":{"summary":summary,
            "requestBody":{"required":true,"content":{(mime):{"schema":body}}},
            "responses":{"200":response}}});
    }
    Json(
        json!({"openapi":"3.1.0","info":{"title":"Soulsteads Voice","version":env!("CARGO_PKG_VERSION")},"paths":paths}),
    )
}
