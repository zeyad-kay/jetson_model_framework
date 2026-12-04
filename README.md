# Jetson model framework

Real-time EMS scene capture on a Jetson. A phone streams audio and video to the Jetson; model
services transcribe the audio, build a structured **electronic Patient Care Report (ePCR)** from
the transcript, and segment the video, all live while the session is recorded.

## Setup

### Prerequisites

- **A Jetson with JetPack** (developed on L4T R39) and about **100 GB of free disk**: the three
  model images are built on NVIDIA's PyTorch and NeMo images, over 30 GB each.
- **Docker with Compose v2 and the NVIDIA Container Toolkit**, with `nvidia` as Docker's
  **default runtime**. `docker-compose.yml` doesn't request GPUs itself, so the model services
  only get one through the default runtime. Check with `docker info | grep -i runtime`; if the
  default isn't `nvidia`, set it in `/etc/docker/daemon.json` and restart Docker:

  ```json
  {
    "runtimes": { "nvidia": { "path": "nvidia-container-runtime", "args": [] } },
    "default-runtime": "nvidia"
  }
  ```

  ```bash
  sudo systemctl restart docker
  ```

- **A GPU with MIG** (developed on a Jetson Thor). The model services run on MIG instances
  of the GPU, not the whole GPU: `run.sh` turns MIG on, creates a 2g and a 1g instance (GPU
  instance profiles 83 and 78) if there are none yet, and starts the stack on them. The
  `llm_extraction_service` gets the 2g instance; the `asr_service` and `video_service` share
  the 1g one. `run.sh` needs root, and it switches the Jetson to `multi-user.target` first,
  which stops the desktop.
- **A Hugging Face account and access token**, with access granted to the gated
  [`facebook/sam3`](https://huggingface.co/facebook/sam3) model (request it on the model page).

### 1. Configure

```bash
cp .env.example .env          # then set HF_TOKEN=hf_... in .env
mkdir -p sessions logs/tests run hf_cache dashboard_data   # bind-mounted into the containers; must exist before starting
```

`.env` is required by `docker-compose.yml` and read by every service. `HF_TOKEN` is the only
value you must set; the rest of `.env.example` works as it is. A setting left out of `.env`
uses its default from the service's `config.py`. Restart the affected services after a change
(`sudo ./run.sh` recreates them with the new values; see below).

**Shared**

| Setting | `.env.example` | Meaning |
|---|---|---|
| `HF_TOKEN` | *(empty)* | Hugging Face token; its account needs access to `facebook/sam3`. No service reads it: Compose puts it in every container's environment, where the Hugging Face library picks it up when downloading weights |
| `SAMPLING_RATE` | `16000` | audio sample rate (Hz) of the recording; read by the server and the ASR |
| `LOG_LEVEL` | `INFO` | log level of every service |
| `SESSIONS_DIR` | `/sessions` | session directories, inside the containers (`./sessions` on the host) |
| `LOGS_DIR` | `/logs` | one log per service (`server.log`, `asr.log`, `llm_extraction.log`, `video.log`, `sync_agent.log`, `dashboard.log`), inside the containers (`./logs` on the host) |
| `STATUS_DIR` | `/run/status` | the model services' heartbeats (`<service>.json`), which the server reads, inside the containers (`./run` on the host) |
| `SESSION_MAX_AGE` | `86400` | the model services pick up sessions created at most this many seconds ago |
| `SESSION_ABANDON_TIMEOUT` | `1800` | a model service gives up on a session whose input isn't marked complete once nothing in the session's directory has changed for this many seconds, and marks its output `abandoned` |

**Server** (`SERVER_`)

| Setting | `.env.example` | Meaning |
|---|---|---|
| `SERVER_HOST` | `0.0.0.0` | address the HTTP API listens on |
| `SERVER_PORT` | `8000` | its port (see [Client API](#client-api)) |
| `SERVER_UPLOAD_MAX_AUDIO_BYTES` | `2097152` | the most bytes one audio upload may hold (2 MiB, about 5 minutes of 48 kbps AAC) |
| `SERVER_UPLOAD_MAX_VIDEO_BYTES` | `134217728` | the most bytes one video chunk may hold (128 MiB) |
| `SERVER_RESUME_WINDOW` | `1800` | if the server dies while recording a session, it carries on with it when it starts again if the session's recordings changed within this many seconds; `0`: never (it is marked `aborted`). At most `SESSION_ABANDON_TIMEOUT` (see [If the server dies](#if-the-server-dies)) |
| `SERVER_MONITOR` | `true` | check the services' heartbeats in the background, logging when one goes up or down |
| `SERVER_MONITOR_INTERVAL` | `20` | seconds between heartbeat checks |
| `SERVER_STATUS_TIMEOUT` | `15` | a service whose heartbeat is older than this many seconds counts as down |

**ASR** (`ASR_`)

| Setting | `.env.example` | Meaning |
|---|---|---|
| `ASR_LANGUAGE` | `en-US` | transcription language |
| `ASR_NUM_LOOKAHEAD_TOKENS` | `6` | lookahead of the streaming model (higher = more accurate, more latency) |
| `ASR_DIARIZE` | `true` | tell who spoke when (`nvidia/Nemotron-3-Diarization`): each word has a `speaker`, and segments end at speaker turns; `false` transcribes only |
| `ASR_DIARIZATION_MODE` | `low_latency` | the diarizer's streaming mode: `low_latency` (1.04 s), `very_low_latency` (0.64 s) or `ultra_low_latency` (0.32 s); lower latency is less accurate |
| `ASR_POLL_INTERVAL` | `0.05` | seconds between checks for new audio |
| `ASR_SEGMENT_PAUSE` | `10` | seconds of silence that close a transcript segment |
| `ASR_SEGMENT_MIN_LENGTH` | `30` | seconds of audio a segment holds before it can close: with `ASR_DIARIZE`, it then closes when the speaker talking finishes their turn (so a segment may hold several speakers); without, at the next sentence end |

**LLM extraction** (`LLM_EXTRACTION_`)

| Setting | `.env.example` | Meaning |
|---|---|---|
| `LLM_EXTRACTION_MODEL` | `Qwen/Qwen3-4B-Instruct-2507` | per-segment extraction model |
| `LLM_EXTRACTION_POLL_INTERVAL` | `0.5` | seconds between checks for new segments |
| `LLM_EXTRACTION_LINK` | `true` | attach codes to new extracted entities with `cambridgeltl/SapBERT-from-PubMedBERT-fulltext` (`llm_extraction_service/terminology_linker.py`): ATC to medications, ICD-10-PCS to interventions, each `{"code", "name", "match", "score", "codeable", "system"}`. Needs the code index (`*.emb.npy`, `*.codes.json`) in `llm_extraction_service/terminology/index/`, which git ignores (too big for GitHub) and has to be copied in: without it the codes are `null`, and without the directory the service fails at startup. `false` skips linking and doesn't load SapBERT |
| `LLM_EXTRACTION_DIR` | *(not set: the `llm_extraction_service/` directory)* | the service's directory; the code index is read from `<LLM_EXTRACTION_DIR>/terminology/index` |
| `LLM_EXTRACTION_PROMPTS_DIR` | *(not set: `<LLM_EXTRACTION_DIR>/prompts`)* | prompts: `separated/<category>.txt` (one prompt per category, named after it: one model call per prompt, given the category's earlier records and the new segment, and returning only what the new segment states; a file named after no category, or a category with no file, fails at startup; the demographics and mechanism of injury calls stop once those are complete and 2 segments in a row added nothing), `_shared.yaml` for the fragments they use (startup fails on a placeholder with no fragment, a `<name>_fields` section named after no prompt, or `intervention_categories`, `medication_routes` or a `<category>.entities` list that doesn't match `schema.py`) |

**Video** (`VIDEO_`)

| Setting | `.env.example` | Meaning |
|---|---|---|
| `VIDEO_PROMPT` | `wound` | text prompt naming what SAM 3 segments |
| `VIDEO_PROBE_TIMEOUT` | `60` | seconds to wait for the video stream to become readable |
| `VIDEO_MIN_SCORE` | `0.9` | minimum detection score, 0–1, of an object for its frame to be saved |
| `VIDEO_JPEG_QUALITY` | `90` | JPEG quality of the saved frames, 1–95 |
| `VIDEO_POLL_INTERVAL` | `0.05` | seconds between checks for new frames |

**Sync agent** (`SYNC_`, on the Jetson)

| Setting | `.env.example` | Meaning |
|---|---|---|
| `SYNC_DASHBOARD_URL` | `http://127.0.0.1:8080` | the dashboard the sessions are pushed to (`127.0.0.1` while it runs on the Jetson too) |
| `SYNC_INTERVAL` | `2` | seconds between passes over the sessions: a live session's changes reach the dashboard within about this long |
| `SYNC_HEARTBEAT_INTERVAL` | `10` | seconds between heartbeats |
| `SYNC_LIVE_WINDOW` | `120` | a session still recording or processing shows as stalled once none of its files has changed for this many seconds |
| `SYNC_MAX_AGE` | `86400` | only sessions at most this many seconds old (by `session.json`) are pushed; `0` pushes every one, recordings and all |
| `SYNC_CHUNK_SIZE` | `1048576` | bytes per request when uploading a recording |
| `SYNC_TIMEOUT` | `30` | seconds to wait for the dashboard to connect, or for each read of its reply |

**Dashboard** (`DASHBOARD_`, in the cloud; on the Jetson for the demo)

| Setting | `.env.example` | Meaning |
|---|---|---|
| `DASHBOARD_HOST` | `0.0.0.0` | address the dashboard is served on: the page, and the sync agent's uploads |
| `DASHBOARD_PORT` | `8080` | its port |
| `DASHBOARD_DATA_DIR` | `/data` | where it keeps the pushed sessions (compose mounts `./dashboard_data` there) |
| `DASHBOARD_OFFLINE_AFTER` | `30` | a live session shows as offline once the device hasn't been heard from for this many seconds |

### 2. Build and start

```bash
docker compose build             # first build downloads the NVIDIA base images; takes a while
docker compose build server_test # the tests image (profile "test", so built by name)
sudo ./run.sh                    # sets up the MIG instances and starts the six services, not the test clients
docker compose ps                # server, the three model services, the sync agent and the dashboard: all "Up"
docker compose logs -f           # wait for "waiting for a session" from each model service
```

`run.sh` passes its arguments on to `docker compose up -d`, so `sudo ./run.sh <service>`
starts (or recreates) one service. Each model service is given its MIG instance as
`CUDA_VISIBLE_DEVICES`, from the variables `MIG_1G` and `MIG_2G` that `run.sh` reads from
`nvidia-smi -L` and exports (`docker-compose.yml`). The instances, and so their UUIDs, are made
anew after a reboot, so run `run.sh` again then. Start or recreate the model services through
`run.sh`, not `docker compose up` on its own: without the variables, Compose warns that they
aren't set and gives the services an empty `CUDA_VISIBLE_DEVICES`, so they see no GPU.
`docker compose restart` and `stop` keep a container's settings, so they're fine. The model
services run with `privileged: true`.

A model service that isn't ready yet when a session starts (starting a session reports it as
`false` in `services`) takes the session up once it is ready.

On first start the model services download their weights from Hugging Face into `./hf_cache`,
which is mounted into each of them as the Hugging Face cache, so they're downloaded once, not
again whenever a container is recreated.

The server uses host networking: clients (the phone, on the Jetson's network) reach it at the
Jetson's address on port **8000** (HTTP). Code under `common/` and each
service directory is mounted into the containers, so `docker compose restart <service>` picks up
edits; Dockerfile changes need `docker compose build` first.

To check the whole pipeline end to end, see [Testing the live stack](#testing-the-live-stack);
to test one model service on its own, see [Integration tests](#integration-tests).

### 3. Stop

```bash
docker compose down
```

## How it works

```
phone ──HTTP :8000──▶ server ──▶ sessions/<id>/session.json ──▶ asr_service / llm_extraction_service /
        │               │           (and the done markers)        video_service
        │  AAC ─────────┼──▶ audio/audio.aac ──▶ ffmpeg (decode) ──▶ audio/audio.pcm
        └─ MP4 chunks ──┴──▶ video/chunks/000000.mp4, ... ──▶ ffmpeg (remux) ──▶ video/video.ts
```

1. The client sends `POST /sessions` (see [Client API](#client-api)). The server creates
   `sessions/<id>/` with `session.json` (`{"id", "created", "services"}`), which the services
   find on disk, and replies with an `audio_upload_url` and a `video_upload_url`.
2. The client records its audio and video to files and uploads them as it goes. The server
   decodes the audio to 16 kHz PCM and remuxes the video to MPEG-TS as they come, and the
   services follow those files as they grow.
3. Once everything is uploaded, `POST /sessions/<id>/stop` ends the session: the server
   finishes converting what it holds, marks each recording complete (`audio.pcm.done`,
   `video.ts.done`), and then replies. Each service finishes the input already recorded. The
   server then exports `audio/audio.mp3` and `video/video.mp4` in the background, one session at
   a time, each written atomically. When the server starts, it exports any session a previous
   run left unexported (a crash, a kill mid-export, or a session still recording when it was
   stopped; on SIGTERM the export already running finishes, and the queued ones wait for the
   next start).

### Client API

The client (the phone app) uses one HTTP API on port 8000, JSON replies throughout
(`server/api.py`, which defines every route). Nothing is streamed: the client records the audio
and video to files and uploads them as it goes, so nothing recorded while the network is down
is lost, however long the outage. (They used to be published over RTSP, through MediaMTX, and
started and stopped over a raw TCP socket. A backlog sent after a drop arrived before the
server's recorders had reconnected and was lost, and recording inside MediaMTX doesn't help:
its recorder resets, dropping what comes, once the media it is sent runs more than about 5 s
ahead of the clock.)

```
POST /sessions                         start a session
POST /sessions/<id>/stop               stop it, once everything is uploaded
PUT  /sessions/<id>/audio?offset=<n>   body: the audio stream's bytes from byte n
GET  /sessions/<id>/audio              how many bytes of audio the server holds
PUT  /sessions/<id>/video/<n>          body: video chunk n (from 0), a whole MP4 file
GET  /sessions/<id>/video              how many video chunks the server holds
```

A request no route takes gets `404` (`405` if its URL is another method's). A refused request's reply has `"error"`.

**Sessions.** The server runs one session at a time.

| Request | Reply |
|---|---|
| `POST /sessions` | `201 {"session_id", "audio_upload_url", "video_upload_url", "max_audio_bytes", "max_video_bytes", "services"}`. The URLs use the address the client reached the server at; `max_audio_bytes` / `max_video_bytes` are the most bytes one audio upload / one video chunk may hold (`SERVER_UPLOAD_MAX_AUDIO_BYTES` / `SERVER_UPLOAD_MAX_VIDEO_BYTES`); `services` says which model services are up (one that is down picks the session up once it is back). A session still active is ended first, as if stopped. `500 {"error"}` if it couldn't be started |
| `POST /sessions/<id>/stop` | `200 {"session_id", "audio_received", "video_received"}`: what the server holds of each, once both recordings are finished. `409` if the session isn't the active one (it was stopped, or another has started since), `404` if the server doesn't know it |

The client stops a session only once it has uploaded everything it recorded, including any
backlog from a network drop. The stop ends both streams with what the server holds, waits for
the server to finish converting them, marks each recording complete `ok` (`failed` if it
couldn't be written), and replies; the reply's counts let the
client check them against what it uploaded; uploads after it get `410`. If the server is
stopped during a session, the session ends the same way. If the server dies during a session,
it carries on with it when it is back (see [If the server dies](#if-the-server-dies)): the
client's requests fail meanwhile, and once it is back its uploads go on from the server's count
as after any failed upload. Requests about any other session from an earlier run of the server
get `404`: if that run was cut off by a crash or a kill, it marked the session `aborted` when it
started again.

**Uploads.** Every upload reply is JSON with `received`, what the server holds: bytes of audio,
chunks of video (so also the number of the next chunk). It is the client's pointer for each:
the client never moves it itself, but sets it to the `received` of every reply, so a reply that
was lost costs nothing but a retry. Each upload must start exactly at `received`: one request
at a time per stream keeps each in order.

| Reply | When |
|---|---|
| `200 {"received"}` | stored as uploaded (`audio/audio.aac`, `video/chunks/<nnnnnn>.mp4`: `000000.mp4`, `000001.mp4`, ...), on disk and synced, when the reply is sent; then converted, in order, into the recording the services read |
| `409 {"error", "received"}` | not where what the server holds ends: a gap, or a retry of what it holds already (its reply was lost). The server replies before taking the body (it reads and drops it, then closes the connection); only if another request stored the same piece meanwhile does it find out after reading the body. Upload from `received` |
| `400 {"error"}` | a missing or bad `offset` or chunk number, or a bad `Content-Length` |
| `411 {"error"}` / `413 {"error", "max_bytes"}` | no `Content-Length` / more than `max_audio_bytes` or `max_video_bytes` (from `POST /sessions`) |
| `404 {"error"}` | no such session (in this run of the server) |
| `410 {"error", "received"}` | that stream of the session has finished: no more uploads |
| `500 {"error"}` | the server couldn't store it; retry |

An upload is stored whole or not at all: one whose body is cut off keeps nothing.

A client may send an upload's headers with `Expect: 100-continue` and wait for `100 Continue`
before sending its body (OkHttp does when the request has the header). The server sends it only
once the upload has been checked: a refused upload (`409`, `413`, `404`, `410`, `400`) gets
its reply instead, and its body is never sent. That matters most for a retried video chunk
(its reply was lost): without the header, all of it goes up again only to be refused. A
refusal that leaves the body unread closes the connection either way.

**Audio** is **one continuous AAC stream in ADTS format**, recorded to a file that grows
(Android: `MediaRecorder` with `OutputFormat.AAC_ADTS`; iOS: Core Audio's
`kAudioFileAAC_ADTSType`; or an encoder whose frames get a 7-byte ADTS header each). Not M4A,
which can't be read until it is finished, and not a separate file per chunk: each would start
with the encoder's priming and end padded, a gap at every boundary. Each ADTS frame carries its
own header, so the stream can be cut anywhere, mid-frame included; the server appends the pieces
to `audio/audio.aac` and decodes the whole with one ffmpeg, the same audio as decoding the file
in one go. Any sample rate and bitrate; 48 kbps mono is plenty for speech.

**Video** is a series of self-contained MP4 files ("chunks"), numbered from 0, each starting on
a keyframe (Android: `MediaRecorder.setNextOutputFile` moves on to the next file without a gap;
iOS: a new `AVAssetWriter` per chunk). The server stores each as `video/chunks/<nnnnnn>.mp4` before
it replies, then remuxes it to MPEG-TS without re-encoding, its timestamps carrying on from
where the chunk before ended, and appends it to `video/video.ts`. Only the first video stream
is kept: the audio comes from the audio upload. A chunk that isn't a readable MP4 with a video
stream is still taken and counted (`200`), but the remux skips it and moves it, under the same
name, to `video/rejected/`.
A chunk can be of any length and size up to `max_video_bytes`; a few to 20 seconds is usual.

The client loop (`tests/integration/server/client.py` is a reference client: `ServerClient` for the
sessions, `AudioUploader` and `VideoUploader` for the uploads):

```
received = GET                                    # on (re)connecting
every few seconds, or when the recording ends:
    while there is something past received:       # audio: bytes; video: finished chunks
        try:   received = PUT(it).received        # audio: file[received : received + max_audio_bytes] at offset=received
                                                  # video: chunk number received
        except network error: back off (1 s, 2 s, 4 s ...), then received = GET
POST /sessions/<id>/stop                          # once both are all uploaded
```

The reference client uploads every 2 s, as `server_test` runs it (the interval is a
parameter), backs off up to 8 s between tries and gives up after 5, and stops on a `404` or
`410`.

Live, each upload is what was recorded since the last; after a drop, the backlog goes up back
to back. Upload the audio's backlog before the video's when catching up: the transcript and
the extraction need only the audio. The transcript lags the recording by the upload interval,
the video service by the chunk length.

There is no authentication or encryption. The phone apps need plain
HTTP to a local address allowed: on iOS, `NSAllowsLocalNetworking` in the app's Info.plist
(App Transport Security), plus the Local Network permission; on Android (API 28+), cleartext
traffic for the server's address in a network security config.

### Done markers

A file that is written as the session goes on is marked complete by its writer with
`<file>.done` next to it, `{"status": ...}`, once it will write no more. Whoever follows
the file reads the rest and stops, without waiting for a timeout. Each writer marks its
output even when it fails, and writes the marker after its last write; readers check the
marker before reading (`done_marker`, `write_done` in `common/io.py`).

| Status | Means |
|---|---|
| `ok` | the file is complete |
| `failed` | its writer failed part way; the file holds what it wrote until then |
| `aborted` | a recording the server was cut off from by a crash or a kill and doesn't carry on with when it starts again: one of an older session than the newest (by `session.json`), the newest session's when nothing in it (`session.json`, the recordings, the waiting chunks) changed for `SERVER_RESUME_WINDOW` seconds or that is `0`, or the other recording when only one of the newest session's was marked complete; the server marks it when it starts again |
| `abandoned` | a service gave up waiting for its input, which nobody marked complete and nothing in the session changed for `SESSION_ABANDON_TIMEOUT` seconds; it processed all the input there was |

Each marker's status is about its own file: a service whose input ended `aborted` or
`failed` still marks its output `ok` once it has processed all of that input.

| Marker | Written by | Ends |
|---|---|---|
| `audio/audio.pcm.done` | server, when the session ends (the stop, a new session started over it, or SIGTERM) and what it holds of the audio is decoded (before the export). A session with no audio gets the marker (`ok`) but no `audio.pcm` | `asr_service`'s session |
| `video/video.ts.done` | server, when the session ends and what it holds of the video is remuxed (before the export) | `video_service`'s session |
| `transcript/segments.json.done` | `asr_service`, after its last segment | `llm_extraction_service`'s session |
| `extractions/extractions.done` | `llm_extraction_service`, after its last segment | |
| `video/wounds.done` | `video_service`, after its last frame | |

The sync agent reads every marker to work out a session's state, which it pushes to the
dashboard (see [Dashboard](#dashboard)).

Each service also uses its own marker to tell whether it still has work in the newest
session (see below).

## Services

| Service | Reads | Writes | Model |
|---|---|---|---|
| `server` | the client's commands and uploads | `audio/audio.aac` (as uploaded) → `audio/audio.pcm` → `audio.mp3`, `video/video.ts` (the uploaded chunks, remuxed) → `video.mp4` (remuxed, not re-encoded) | none (CPU-only) |
| `asr_service` | `audio/audio.pcm` | `transcript/segments.json` (`[{"segment_id", "start", "end", "text": [{"word", "start", "end", "speaker"}]}, ...]`; `speaker` numbers the session's speakers from 0 in order of arrival, `null` if no one was heard yet, and is there only with `ASR_DIARIZE`). Only closed segments are written, and the file is replaced atomically when one closes, so a reader never sees a segment change or a partial write | `nvidia/nemotron-3.5-asr-streaming-0.6b`, with `nvidia/Nemotron-3-Diarization` |
| `llm_extraction_service` | `transcript/segments.json` | the ePCR as a log of per-segment records: `extractions/<category>.json` (one file per category: `medications`, `interventions`, `vital_signs`, `mechanism_of_injury`, `demographics`, `medical_history`, `patient_condition` (complaints, mental status, abnormal findings and suspected injuries, each with its clinical name and body site when stated); `[{"segment", "extractions": [...]}, ...]`, a record for each segment that stated something new for the category; each validated against `llm_extraction_service/schema.py`, with each quote a `{"text", "time"}` object; medications are actions on administrations, a bolus given or an infusion started, each with an id, then updated by id: details stated later, a new rate, stopped), `medication_administrations.json` (each administration's current state, merged from those actions) and `progress.json` (the last segment taken in), then `extractions.done` when the session's last segment is in | `Qwen/Qwen3-4B-Instruct-2507`; with `LLM_EXTRACTION_LINK`, `cambridgeltl/SapBERT-from-PubMedBERT-fulltext` for the codes |
| `video_service` | `video/video.ts` | `video/wounds/*.jpg` and `*.box`, and `video/progress.json` (how far it got) | `facebook/sam3` |
| `sync_agent` | `extractions/*.json`, `video/wounds/`, the exports, and the done markers (read-only) | nothing on the Jetson: it pushes them to the dashboard | none (CPU-only) |
| `dashboard` | what the sync agent pushes (it never reads the sessions directory) | `DASHBOARD_DATA_DIR`, and a web page on port 8080 (Flask) | none (CPU-only) |

The services find their sessions on disk; nothing tells them a session started or
ended. The shared service logic is `WorkerService` in `common/service.py`. The server
records one session at a time, so a service only ever works on the newest session (the
directory with the newest `session.json`): the live one, or the last one recorded. It works on
it if:
- its `session.json` is at most `SESSION_MAX_AGE` seconds old;
- its `services` list (if any) names the service;
- the service's own output marker is missing (`segments.json.done`, `extractions.done`,
  `wounds.done`).

Older sessions are never picked up, finished or not. A session the service is already
working on is still finished if a newer one starts meanwhile. A session is tried once per
run of the service.

A service that crashed, or was stopped (`docker compose stop`, which ends its session
without marking it if its input wasn't complete), takes up the newest session again when
it comes back, whether it is still live or done recording. It carries on where it left
off instead of starting over:

| Service | Carries on from |
|---|---|
| `asr_service` | the end of the last segment in `segments.json`: those segments are kept, and the model decodes the audio from there as a new stream. The words of the segment that was still open are transcribed again. With `ASR_DIARIZE`, the diarizer starts over too, so the speakers are numbered again from 0 and a speaker's number may differ from before. |
| `llm_extraction_service` | the segment after the one `extractions/progress.json` names, with the records in the category files. A complete category that had stopped being prompted is prompted again until it has been quiet for long enough again. |
| `video_service` | the frame after the last one `video/progress.json` counts (`{"frames", "seconds", "saved", "best_score", "best_seconds"}`). The video is decoded from its start again, but the frames before are not segmented. |

To redo the newest session from scratch, delete the service's outputs and its marker.

### If the server dies

The server restarts on its own (`restart: unless-stopped`) and carries on with the session it
was recording, so the phone goes on uploading to the same session:
- When it starts, if the newest session has neither recording marked complete and its
  recordings changed within `SERVER_RESUME_WINDOW` seconds (1800 by default), that session is
  active again (`resumable` and `SessionManager.open` in `server/sessions.py`).
- What it holds is what is on disk: the length of `audio/audio.aac`, and the video chunks
  converted plus those still in `video/chunks/`. Every upload is on disk before the reply that
  acknowledges it, so that is at least what the phone was told. The phone uploads from the
  server's count (`GET .../audio`, `GET .../video`), as it does after any failed upload, so it
  needs to do nothing special: its uploads fail while the server is down, and once it is back
  they go on from there.
- The audio decoder decodes `audio/audio.aac` again from its start and appends to
  `audio/audio.pcm` only what that doesn't hold yet. The same bytes decode to the same PCM
  however they are fed, so `audio.pcm` ends up as one decoder would have made it.
- The video remuxer records its progress after each chunk in `video/remuxed.json` (the chunks
  converted, where the next one's timestamps start, how long `video.ts` is), and carries on
  from there: it cuts `video.ts` back to that length (a chunk appended but not recorded is
  remuxed again, to the same bytes) and deletes the chunks it had converted.
- The model services read the recordings as they grow, as before; they notice nothing but a
  pause.

`server_test` tests this against the real server on every run (see the tests below): it kills
the server while recording and again while it exports. When the server starts, it deletes the
leftovers of writes a crash cut short (`.incoming-*`, `video/.remux-*`) in every session. The
remuxer deletes `video/remuxed.json` once the video has finished (and keeps it if it failed). A planned stop (`docker compose stop
server`, SIGTERM) still ends the session, as before.

A session whose input is never marked complete can't hold the services up for good:
- When the server starts, it marks the recordings a previous run left unfinished (a
  session with no `audio.pcm.done` or `video.ts.done`) `aborted` (`abort_unfinished` in
  `server/sessions.py`), so the services finish those sessions; all but the session it
  carries on with.
- A service gives up on its session once its reader has had nothing new and nothing in the
  session's directory has changed for `SESSION_ABANDON_TIMEOUT` seconds, and marks its output
  `abandoned`. For when the writer is gone and the server doesn't restart, e.g. an
  integration test that was killed. A live session's recordings keep growing, so it
  never looks idle.

Each service writes a heartbeat to `STATUS_DIR/<service>.json` every 5 seconds:
`{"service", "pid", "state", "session", "updated"}`, where `state` is `loading`, `idle`,
`working` or `stopped`. The server counts a service as up while its heartbeat is at most
`SERVER_STATUS_TIMEOUT` seconds old and it is idle or working. Files are the only way the
server and the services talk: the server never calls a service, and a service never calls
the server.

Every session runs in the same steps:

| Step | Does |
|---|---|
| `resume(session_dir)` | reads where an earlier run of the session left off, from the session's outputs (a no-op unless the service overrides it; all three do, see the table above); `open_reader` and `setup` then carry on from there |
| `open_reader(session_dir)` | returns the reader of the session's input: `read()` gives the next input (a dict) or `None`, and raises `EOFError` once the input has finished for good; `close()` releases it |
| `setup(session_dir)` | opens the session's outputs and starts the model (`model.start()`) |
| `poll()` | the reader's next input, or `None`; raises `SessionDrained` once the reader finds the input finished (its upstream marked it complete), once the session is given up on, or at shutdown once the reader has nothing new |
| `predict(inputs)` | runs the model on that input (`model.predict(inputs)`) |
| `save(inputs, outputs)` | writes what it produced to the session directory |
| `cleanup()` | stops the model (`model.stop()`), calls `finalize_outputs()` (a no-op unless the service overrides it; the ASR closes its transcript files and writes the last segment) and marks `output_path(session_dir)` complete (its output marker, `session_status`: `"failed"` after a failure, `"abandoned"` if the session was given up on, else `"ok"`; none if shutdown interrupted the session), after the reader is closed; always runs |

`poll`, `predict` and `save` repeat until the session drains. `poll`, `predict` and `cleanup` are
implemented by `WorkerService`, so a service implements only `load_model`, `output_path`,
`open_reader`, `setup` and `save` (and `resume` if it can carry on a session, `finalize_outputs` if it has outputs to finish). Models share the `StreamingModel` interface in `common/model.py`
(`start`, `predict`, `stop`): they never read files or wait for input; the service's reader does.
Each service's reader and model:

| Service | Reader: `read()` gives | Model: `predict()` returns |
|---|---|---|
| `asr_service` | `PcmReader` (`asr_service/reader.py`): `{"samples", "final"}`, the next chunk the model decodes (`Nemotron.chunk_span`, overlapping the one before), once recorded; the final read is the rest, shorter than a chunk | `Nemotron`: `{"fragments": [(text, seconds)], "seconds"}`; it runs the model's streaming `generate()` on a thread, fed one chunk per `predict()`. With `ASR_DIARIZE`, each fragment is stamped with when it was said (to the encoder frame, 80 ms), and `"turns"` is added, who spoke when in the audio the diarizer scored (`[{"start", "end", "speaker"}]`); `SpeakerSegmentTracker` gives each word the speaker who talks the longest around its first token (from a margin before it to its end: the model emits tokens a little late), or the nearest speaker if no one does, and ends a segment at the first speaker change once it is `ASR_SEGMENT_MIN_LENGTH` long |
| `llm_extraction_service` | `SegmentReader` (`llm_extraction_service/reader.py`): the next new segment | `QwenExtractor`: `{"segment", "start", "end", <category>: [...], "medication_administrations"}`, every category's records so far |
| `video_service` | `FrameReader` (`video_service/reader.py`): `{"frame", "seconds"}` | `Sam3`: `{"object_ids", "scores", "boxes"}` |

## Layout

```
server/                   the client's HTTP API (api.py: the routes; listener.py: HTTP), sessions (sessions.py), uploads (uploads.py: the raw stores; converters.py: decoding and remuxing them), service heartbeats (services.py)
asr_service/              streaming speech recognition and diarization, segmented at speaker turns, sentence ends and pauses
llm_extraction_service/   live ePCR, extracted per segment (prompts/, schema.py, terminology_linker.py, terminology/index/)
video_service/            SAM 3 video segmentation
sync_agent/               pushes the sessions to the dashboard (agent.py: the loops; cloud.py: the dashboard's ingest API; sessions.py: reading the session directories)
dashboard/                web dashboard of a session's ePCR timeline, from what the sync agent pushes (app.py: the routes; store.py: what it keeps; epcr.py; static/)
common/                   shared WorkerService, StreamingModel, config, logging, file helpers
run.sh                    sets up the GPU's MIG instances and starts the stack on them
tests/                    unit tests (unit/), integration tests (integration/: one per service, and the server's reference client), their Dockerfile
sessions/                 one directory per session (created at runtime)
logs/                     one log file per service, and the test runs' logs (tests/)
run/                      the model services' heartbeats
hf_cache/                 the Hugging Face cache the model services share (weights downloaded once)
dashboard_data/           what the dashboard keeps of the pushed sessions
```

## Dashboard

The `dashboard` service serves a web page of a session's ePCR timeline at
`http://<host>:8080/` (`DASHBOARD_PORT`). It belongs in the cloud: the Jetson is on cellular,
behind the carrier's NAT, so nothing can connect to it. Instead the `sync_agent` service on the
Jetson connects out and pushes the sessions to the dashboard (`SYNC_DASHBOARD_URL`), which keeps
them (`DASHBOARD_DATA_DIR`) and serves the page from them; it never reads the sessions
directory. For the demo both run on the Jetson (`docker-compose.yml`); deployed, run only the
`dashboard` service on a server and point `SYNC_DASHBOARD_URL` at it. There is no
authentication yet.

The sync agent (`sync_agent/`, standard library only) is the only one that reads the sessions.
Every 2 s (`SYNC_INTERVAL`) it works out each session's state from its done markers, and pushes
its snapshot whenever it changed: the state, the extraction service's output in `extractions/`
(each `<category>.json`, `medication_administrations.json` and `progress.json`) as written, and
the wound images and their `.box` files, uploaded before the snapshot that names them. On a second thread it uploads the
exported recordings once the session has stopped recording, 1 MiB at a time (`SYNC_CHUNK_SIZE`),
going on from where the dashboard's copy ends after a dropout or a restart, so a long upload
never holds up the live view. It always pushes the latest state, never a change to replay, so a
coverage dropout loses nothing: the next pass after it sends whatever changed meanwhile.
Snapshots are gzipped, and tagged so that a restarted agent doesn't push again what the
dashboard already holds. A heartbeat every 10 s tells the dashboard the device is up, and
answers with what the dashboard holds, so a dashboard that lost a session's snapshot or wound
images is sent them again (a lost recording only after the agent restarts). Only sessions at
most a day old (by `session.json`) are pushed (`SYNC_MAX_AGE`), so a first start doesn't upload
every old recording over cellular; nothing more of a session is pushed once it is older,
not even the rest of a recording.

The page re-reads the selected session every 2 s (getting `304` while it hasn't changed), so it
follows a session as it is recorded, and the list of sessions every 10 s.
`dashboard/epcr.py` builds the page's ePCR from them, without a model: each item is placed at
its earliest quote, demographics show their latest statement and the mechanism of injury its
latest description, and medications come from their administrations, so an infusion is a bar
from when it was started to when it was stopped (or to the latest segment while it runs).
The dashboard builds the ePCR, so the page can change without touching the Jetson, and the
page loads nothing from the internet but the dashboard.

- **Header:** the patient's sex and age (`demographics`; the tooltip adds the weight), the
  latest mechanism of injury, and the session's state, from its done markers: **Recording**
  until the server marks both recordings complete, then **Processing** until every service
  the session is for (its `session.json`) marks its output complete, then **Done**. A session
  still recording or processing whose files haven't changed for `SYNC_LIVE_WINDOW`
  seconds shows as **Stalled** (a service may be down), and one still recording or
  processing while the dashboard hasn't heard from the device at all for
  `DASHBOARD_OFFLINE_AFTER` seconds as **Offline** (no coverage, or the Jetson is off; also
  after the dashboard restarts, until the device is next heard from). A marker whose status
  isn't `ok` (`failed`, `abandoned`, `aborted`) is added to the badge, e.g. *Done · extraction
  failed* (*N problems* for several), and turns it amber; its tooltip gives the last update,
  what the session still waits for, and every problem. The dashboard lists every session it
  holds, and keeps them.
- **Download** (top right): downloads `session-<id>.zip` (uncompressed, streamed) with the
  recordings the server exported (`audio.mp3`, `video.mp4`) that the dashboard holds whole.
  The button is enabled once the session has ended and at least one has been uploaded from
  the device; until then it is disabled, and its tooltip says why. Uploads are written to a
  `.part` file and renamed when complete, so the zip never holds a half-uploaded file.
- **Injuries:** the complaints, findings and suspected injuries of `patient_condition`. A
  front and back body map marks each where its name or body site names a body part (*left
  side of the neck*, *jaw*, *chest*…). The locations are numbered: a badge on the map and a
  chip (number and name) per location, and the list below gives every injury with the
  numbers of its locations, so injuries at the same spot share a number. An item that names
  no body part has no location, and a side that isn't named marks both. Clicking a badge, chip
  or list item finds it on the timeline. The bottom half of the panel shows the wound images a model
  predicts into the session's `video/wounds/*.jpg` (or `.jpeg`, `.png`), one at a time, in video order (by the
  timestamp in the name, `000012.340.jpg`), with how far into the video each was taken
  (images without one come last, captioned with their clock time). The **Boxes** switch (on
  by default, remembered by the browser) draws each image's bounding boxes (its `.box` file)
  over it. The latest shows by default and new ones replace it as they arrive; the left and
  right arrows (or the arrow keys) step through the rest, and clicking an image opens it full size.
- **Medical history** (right column, top): the medical history grouped by kind (patient
  history, comorbidity, family history), each item's quotes with when it was first mentioned;
  hover or focus one for every time it was mentioned. It isn't on the timeline.
- **Vital signs** (right column, bottom): the latest reading of each vital sign (BP, MAP, HR,
  SpO₂, RR, EtCO₂, temperature, GCS, glucose, …) as a tile with when it was read; hover or
  focus one for a chart of all its readings over time (systolic and diastolic for BP). Vital
  signs aren't on the timeline.
- **Patient timeline:** three lanes on one time axis. *Patient condition* is the patient's
  condition (complaints, mental status, findings, suspected injuries), *Medications* the
  medication administrations (a bolus is an event, an infusion a bar from start to stop, with
  a dot at each rate change), *Interventions* the interventions. Times are elapsed from the
  start of the recording. Hover or focus an event for its details, every time it was
  mentioned and the transcript quotes; a lane labels at most three rows of events, and the
  rest show as dots with the same details.
- **Controls:** the session picker (each with its start time, its state unless done, and ⚠ if
  it has problems; by default the newest live session with an ePCR, else the newest live one,
  else the newest with an ePCR, else the newest; `?session=<id>` in the URL picks one, and
  picking one sets it), the visible span (10 min, 20 min, 1 h, All), and **Follow**, which
  keeps the latest events in view, turns off when you scroll back or click an injury, and
  back on when you scroll to the end.

The dashboard's server is `dashboard/app.py` (Flask; what it keeps: `store.py`); the page is
`dashboard/static/`. Its JSON is also available directly: `GET /api/sessions` lists the
sessions, and `GET /api/sessions/<id>` (with an `ETag`: `304` while unchanged) returns one session with its ePCR (`epcr`), its wound images
(`wounds`: `[{name, time, seconds, url, boxes}]`), each served at
`GET /api/sessions/<id>/wounds/<name>` (`.jpg`, `.jpeg` or `.png`, and the `.box` file of its
bounding boxes at `boxes`), and its download, `GET /api/sessions/<id>/download`, once a
recording is uploaded whole. The sync agent's side is `/ingest/...` (see `dashboard/app.py`): a
heartbeat, what the dashboard holds of a session, and `PUT`s of its snapshot, wound files and
recording pieces (a piece that doesn't start where the dashboard's copy ends gets `409`).
Request bodies are capped at 64 MiB.

## Testing the live stack

`server_test` (see [Integration tests](#integration-tests)) drives the server like the phone
app: it starts a session, uploads `tests/integration/server/inputs/audio.aac` and `video.mp4` in
real time as the app records them (the audio as a growing file every 2 s, the video in 2 s MP4
chunks), and stops the session. The server's sessions name every model service, so with the
whole stack up it goes through the server to every service at once, and it is the one test of
the handoffs between them (ASR to extraction). Start the stack and build the tests image first
([Setup](#setup), step 2), wait for each model service's "waiting for a session", then:

```bash
docker compose run --rm server_test                # crashes the server twice to test recovery
docker compose run --rm server_test --no-restart   # an ordinary session, no crashes
```

The server takes one session at a time, and starting one ends the active one, so run it only
when no real session is in progress, and one at a time. Its checks are about the server only
(see the table below); what the model services made of the session is for you to look at. Its
session id is in its log (`logs/tests/server-<YYYYmmdd-HHMMSS>.log`), and everything lands in
`sessions/<session_id>/`:

| While streaming | After the stop |
|---|---|
| `audio/audio.aac` and `audio/audio.pcm` grow with each upload | `audio/audio.pcm.done`, then `audio/audio.mp3` |
| `transcript/segments.json`, as each segment closes | the last segment, then `segments.json.done` |
| `video/video.ts` grows by a chunk at a time, plus the video service's output | `video/video.ts.done`, the last frames, `video/wounds.done`, then `video/video.mp4` |
| `extractions/<category>.json`, `medication_administrations.json` and `progress.json`, updated as each segment closes | the last segment's update, then `extractions.done` |

```bash
ls -R sessions/<session_id>
tail -f logs/*.log         # service logs
```

The ASR closes a segment at the first speaker change after 30 s of audio (`ASR_SEGMENT_MIN_LENGTH`;
without diarization, the first sentence end), or after 10 s of silence (`ASR_SEGMENT_PAUSE`), so
`segments.json` and the `extractions/` files may stay empty until a short session ends.

The test's sessions are also pushed to the dashboard, like any other.

## Unit tests

`tests/unit/` tests the services' logic without models or GPUs: the `WorkerService` session
loop and done markers; the ASR's reader, model, segmenting and diarization, the extraction and
video services (with fake models), the extraction model's and Sam3's per-session steps (with
the model stubbed), the video service's `FrameReader`; the server's API, sessions, upload
stores, converters and heartbeats; the sync agent's view of the sessions, the dashboard's API,
and the agent pushing to a real dashboard; and every service's config. There is a directory
per service (`tests/unit/asr_service/`, `server/`, ..., and `common/` for what the services
share), with a file per part of it (`test_asr_reader.py`, `test_asr_model.py`, ...). Run them
in the tests image (`docker compose build server_test`), which has everything they need: pytest, numpy, Pillow, Flask (the
dashboard's) and a full ffmpeg (the server's), with no GPU:

```bash
docker run --rm -v "$PWD":/repo -w /repo --entrypoint python3 jetson_model_framework-tests \
    -m pytest -p no:cacheprovider tests/unit
```

They also run on the host (`python3 -m pytest tests/unit`, with pytest, numpy and Pillow), but
the tests that need a full ffmpeg skip there: the `FrameReader` tests and two upload tests, which
decode real AAC and H.264. So do the dashboard's tests and the sync agent's pushing to it, without Flask.

## Integration tests

Each service has an integration test in `tests/integration/<test>/`: `main.py` (the test),
`inputs/` (what it feeds the service) and `ground_truth/` (what the output is compared
against; the inputs and ground truth are kept out of git and have to be supplied locally). A
model service's test drives the service on its own, without the server. It creates a session
directory the way the server does, with a `session.json` naming only that service, so the
others leave it alone. It then writes the service's input into it as it would arrive live,
marks the input complete, waits for the service to mark its output complete (its `.done` marker,
which must say `{"status": "ok"}`, not `failed` or `abandoned`) and checks its output. Shared code
is in `tests/integration/harness.py`.

| Command | Service | Feeds it | Checks |
|---|---|---|---|
| `docker compose run --rm asr_test` | `asr_service` | `asr/inputs/audio.pcm` (16 kHz mono PCM: the AAC the phone app records, decoded as the server decodes it, the same as `server/ground_truth/audio.pcm`), appended in real time 2 s at a time (`--burst-seconds`), as the server writes it as uploads arrive. Make it from any audio with the two ffmpeg commands in `tests/integration/asr/main.py`'s docstring. Its ground truth, `asr/ground_truth/segments.json`, comes from other models than the service's: `nvidia/parakeet-tdt-0.6b-v3` for the words and `nvidia/diar_streaming_sortformer_4spk-v2` for the speakers, grouped into segments by the service's rule | `segments.json.done` marked `ok`, then the segments (ids in order, none overlapping in time, each with words) and their boundaries against the ground truth (within `--segment-tolerance`, 5 s); then a report of the word error rate against the ground truth, overall and per segment, which never fails the test |
| `docker compose run --rm video_test` | `video_service` | `video/inputs/video.mp4`, in real time | `video/wounds.done` marked `ok`, then `video/wounds/*.jpg` frames were written, each with a `.box` file of bounding boxes |
| `docker compose run --rm server_test` | `server` | `server/inputs/audio.aac` (16 kHz mono AAC-LC, ADTS) and `server/inputs/video.mp4` (H.264 with a keyframe every 2 s), media already encoded as the phone app encodes it, replayed without re-encoding in real time: the audio as a growing file uploaded every 2 s (`--upload-interval`), the video in 2 s MP4 chunks (`--chunk-seconds`). Make them, and the ground truth in `server/ground_truth/`, from any audio and video with the ffmpeg commands in `tests/integration/server/main.py`'s docstring | only what needs the deployed server (the API's replies are unit tested): upload URLs at the address it was reached at, and the configured services named in the start's reply and `session.json` on the sessions volume; after the stop, the server holding all of both, both marked `ok`, and, against `server/ground_truth/`: `audio.aac`, `audio.pcm` and `audio.mp3` byte for byte, `video.ts` and `video.mp4` decoding to its frames, every one, in order (their container bytes differ: the server builds them chunk by chunk); then, for uploads its ffmpeg can't read, audio that isn't AAC marked `failed` and an unreadable MP4 chunk set aside in `video/rejected/`, the video going on without it. Unless `--no-restart`, it also kills the server (SIGKILL) twice and starts it again: while recording (`--restart-after` seconds in, by default halfway through the shorter input), after which the server must log that it carried on with the session; and as soon as the stop's reply is in, while it exports, after which it must log that it exported the session again and leave no partial export. Every comparison is the same as without the crashes |
| `docker compose run --rm llm_extraction_test` | `llm_extraction_service` | `extraction/inputs/segments.json`, one segment every 5 s (`--interval`) | a `<category>.json` of records per category (each for an input segment, in order, not empty), every quote time inside its record's segment, a unique id for each medication administration and an earlier one for each update, `medication_administrations.json` with each once, `progress.json` naming the last segment, `extractions.done` marked `ok`; then a report of the extractions' score against `extraction/ground_truth/` |

### Run a test

```bash
docker compose build server_test               # once: builds the tests image every test uses
sudo ./run.sh llm_extraction_service           # the service under test (see Setup, step 2)
docker compose logs -f llm_extraction_service  # wait for "waiting for a session"
docker compose run --rm llm_extraction_test
```

The test services reuse the image the `server_test` build makes, so rebuild it after changing
`tests/Dockerfile`; `tests/integration/` is mounted into the container, so edits to the tests
need no rebuild. The model services' tests don't need the server; a service that is busy with
a real session finishes it before it picks up the test's.

`server_test` is the other way round: it drives the server like the phone app and needs only
the server (`docker compose up -d server`), no GPU and no model services. Don't run it during
a real session, since starting a session ends the active one. The server's sessions name
every model service, so any that are running also work on the test's sessions (minutes
of media each with the full inputs). Its sessions stay in `sessions/<id>/`; their ids are in its
log. Its inputs are already encoded as the app encodes them, and replayed as they are, so the
run takes as long as the longer input. What the server makes of them is compared with
`server/ground_truth/`, made by the server's own ffmpeg commands in the tests image, which gives
the same bytes because the tests and server images install the same ffmpeg from Ubuntu. The test
refuses to start if the inputs aren't the ground truth's copies (`audio.aac`, `video.mp4`).

A test exits non-zero if any check fails. Its output goes to a log file, not the console (which
only shows the file's path): `logs/tests/<service>-<YYYYmmdd-HHMMSS>.log`, one per run, with each
check as `[PASS]` or `[FAIL]`, the score reports and ffmpeg's warnings. `--test-log-dir` (or
`$TEST_LOG_DIR`) puts it elsewhere. The logger is in `tests/integration/testlog.py`. A model
service's test session stays in `sessions/it-<id>/` for inspection. Model weights are downloaded on the
service's first start, so allow for that before the first run.

#### Resumption

`--restart-after <s>` on `asr_test`, `video_test` or `llm_extraction_test` tests that the service
resumes a session after a crash. Once the service has started on the test's session, the test
waits that many seconds, kills the service's container with SIGKILL (no shutdown, no clean-up)
and starts it again, while it goes on feeding the input. It then checks that the restarted
service logged `resuming after ...` and marked its output `ok`, and runs the same output checks
as without a restart (for `asr_test`, segments that don't overlap in time and boundaries against
the ground truth; its WER report, per segment, shows whether the restart lost or repeated words). Pick a time after the service has written some output
and before it finishes, e.g. `docker compose run --rm asr_test --restart-after 60` (the first
segment of the default audio ends at 37 s). The test talks to Docker through its socket, which
`docker-compose.yml` mounts into the test containers (`tests/integration/docker_api.py`).
`server_test` does the same to the server on every run (see its row above; `--no-restart`
not to).

### Options

Options go after the test's name, e.g. `docker compose run --rm llm_extraction_test --interval 0`.

| Test | Option | Effect |
|---|---|---|
| all but `server_test` | `--dry-run` | print what would be fed to the service, without contacting it |
| all | `--test-log-dir <dir>` | where to write the run's log (default: `logs/tests`) |
| all | `--timeout <s>` | how long to wait for the service to mark its output complete once the input is (`server_test`: for each of the server's replies, and the exports) |
| all | `--restart-after <s>` | kill the service's container that many seconds into the session and start it again, then check it resumed (see Resumption). `server_test` does this anyway; the option says when (default: halfway through the shorter input) |
| all | `--help` | every option |
| `asr_test` | `--audio-file <path>` | another clip, 16 kHz mono PCM (skips the ground-truth checks) |
| `asr_test` | `--burst-seconds <s>` | seconds of audio appended at a time, the app's upload interval (default 2) |
| `asr_test` | `--segment-tolerance <s>` | how far each segment's start and end may be from the ground truth's (default 5) |
| `asr_test` | `--sampling-rate <hz>` | the PCM's sample rate; must match the ASR's `SAMPLING_RATE` (default 16000) |
| `video_test` | `--video-file <path>` | another clip |
| `llm_extraction_test` | `--interval <s>` | seconds between segments; `0` writes them all at once |
| `llm_extraction_test` | `--segments-file <path>` | another transcript to feed, in the ASR's `segments.json` format |
| `llm_extraction_test` | `--score /sessions/<id>` | only log the score report for an earlier session; the service isn't contacted |
| `llm_extraction_test` | `--ground-truth <dir>` | score against other ground truth |
| `server_test` | `--audio-file <aac>`, `--video-file <mp4>`, `--ground-truth <dir>`, `--chunk-seconds <s>` | the inputs (default `server/inputs/audio.aac` and `video.mp4`), the ground truth for them (default `server/ground_truth/`), and each video chunk's length, the video's keyframe interval (default 2; at most half the video) |
| `server_test` | `--host <ip>`, `--port <n>` | where the server is (default `127.0.0.1:8000`) |
| `server_test` | `--upload-interval <s>` | seconds between audio uploads while recording (default 2) |
| `server_test` | `--no-restart` | don't kill the server: an ordinary session, without testing recovery |

Paths are inside the test container, where `tests/integration/` is at `/tests/integration/`
and the sessions directory at `/sessions/`.

### The extraction score

The model's extractions aren't expected to reproduce the ground truth exactly, so the score is
a report and never fails the test. It compares all the extracted items with the ground truth,
`ground_truth/<category>.json`, which holds records in the same shape as the service's output.
Ground-truth and extracted items of a category are paired one to one. Two items can pair when
their quotes share at least half their words and were said at about the same time (the same
phrasing at another moment, like "100 milligrams IV push" for two different drugs, is another
mention). Among the candidates, a pair with the same entity comes first, since one utterance
often gives several items. An item without quotes pairs with one with the same entity instead.
Recall is the share of ground-truth items paired, precision the share of extracted items
paired. For each category it also prints how often a pair agrees on the entity and on the
value (vital signs, demographics) or dose (medications).

### Replaying extraction prompts

`tests/integration/extraction/replay.py` tries a prompt change in minutes instead of a whole
`llm_extraction_test` run. It feeds the test transcript through the extraction model the way
the service does, but only for the categories named and without terminology linking, then
writes the records, every raw model reply (`replies.jsonl`) and the score against the ground
truth to `--out`. It runs on the GPU, in the service's image:

```bash
docker compose run --rm --no-deps -v ./tests:/tests --entrypoint python3 \
    llm_extraction_service /tests/integration/extraction/replay.py interventions \
    --out /tests/integration/extraction/replays/<name>
```

`--segments 1-30` replays only part of the transcript.

### What they don't cover

The model services' tests check one service each, and `server_test` checks only the server.
The handoff between the services (ASR to extraction) is only exercised by the full stack: see
[Testing the live stack](#testing-the-live-stack).
