# Face Recognition Service

**Private, self-hosted people recognition for AI smart glasses.**

When you ask your glasses *"who is that person?"*, the smart glasses app forwards the current camera frame to this service over your local network. It matches against your private gallery of known people using face embeddings and returns name + details if there's a confident match.

**Your face data stays on your server.** Nothing is sent to Google, OpenAI, or any cloud.

---

## ✨ Features

- **Private by design** — all face data stays on your server, never sent to cloud APIs
- **Face embedding gallery** — one or more photos per person; more photos = better robustness to angle/lighting
- **Modular core** — the `recognition/` package has no web dependencies; import it directly from any Python project
- **Web UI** — React + TypeScript interface for enrolling people, managing details, and testing queries
- **FastAPI backend** — thin HTTP transport, easy to deploy

---

## Related Projects

Part of a three-repo local AI smart glasses ecosystem:

- **[AI Smart Glasses](https://github.com/chishiki37/AI-Smart-Glasses)** — The iOS/Android glasses app that sends frames to this service via the `identify_person` tool
- **[Local-Multimodal-LLM-Simulation](https://github.com/chishiki37/Local-Multimodal-LLM-Simulation)** — Python voice gateway for fully local AI

---

## How It Works

- **Local network first**: Designed to be reached from your phone/glasses companion app over your local network using the host's IP or hostname + port. No public exposure required.
- **Modular core**: The `recognition/` package has no web dependencies. It can be imported directly by any Python client.
- **Long-term nice frontend**: React + TypeScript + modern UI (shadcn/ui-inspired) for enrolling people, managing details, and testing queries.

## High-Level Architecture

```
Glasses (DAT SDK) → VisionClaw app (iOS/Android)
                              │
                              │ 1. ~1fps JPEG + audio to Gemini Live
                              ▼
                       Gemini Live (multimodal)
                              │
                              │ "who is this?"
                              ▼
                     tool call: identify_person
                              │
                              │ (app attaches latest frame it has)
                              ▼
              POST /v1/identify  (over your local network)
                              │
                              ▼
              visionclaw-people (this service)
                    ├── recognition/   ← pure library (reusable)
                    │     ├── store (people + embeddings)
                    │     ├── embedder (insightface by default)
                    │     └── identifier (face detect → embed → match)
                    ├── FastAPI thin transport
                    └── web/ (Vite React management UI)
                              │
                              ▼
                    { name, details, confidence } or no_match
                              ▲
                              │ toolResponse
                              │
                       Gemini speaks naturally
```

## Project Layout (Modular by Design)

```
visionclaw-people/
├── recognition/              # ← THE REUSABLE CORE. Import this anywhere.
│   ├── __init__.py
│   ├── models.py             # Person, Match, EnrollmentResult dataclasses
│   ├── protocols.py          # FaceDetector, Embedder, PersonStore protocols
│   ├── store.py              # SQLite + filesystem gallery implementation
│   ├── insightface_embedder.py  # Default high-quality implementation
│   └── identifier.py         # High-level enroll() + identify() orchestrator
├── api/                      # FastAPI HTTP transport (one consumer of the core)
│   ├── main.py
│   ├── routes/
│   │   ├── identify.py
│   │   └── people.py
│   └── schemas.py
├── web/                      # Nice long-term management UI (Vite + React + TS)
│   └── src/
├── scripts/                  # CLI helpers (bulk enroll from folder, etc.)
├── data/                     # Runtime: people/ images + db.sqlite (gitignored)
├── pyproject.toml
└── README.md
```

Any future glasses integration only needs to call the `Identifier` from `recognition`:

```python
from visionclaw_people.recognition import Identifier

ident = Identifier()
matches = ident.identify(frame_bytes_from_rokid_or_meta_display)
for m in matches:
    print(m.person.name, m.confidence, m.person.details)
```

## Quick Start (Host)

```bash
cd projects/visionclaw-people

# Create env (uv recommended, matching your MeetingClaw style)
uv venv
source .venv/bin/activate
uv pip install -e ".[recognition,dev]"

# Or with pip if you prefer
# python -m venv .venv && source .venv/bin/activate
# pip install -e ".[recognition,dev]"
```

Run the server (bind to all interfaces so your network can reach it):

```bash
uv run uvicorn api.main:app --host 0.0.0.0 --port 8765 --reload
```

Note your host's host IP (e.g. `YOUR_HOST_IP`) or MagicDNS name.

Test health:

```bash
curl http://YOUR_HOST_IP:8765/health
```

## Enroll People (via UI or API)

The web UI (when built) or direct API calls let you add people with 1+ photos + freeform details.

Example direct enroll (useful for scripting):

```bash
curl -X POST http://YOUR_HOST_IP:8765/v1/people \
  -F "name=Alex Rivera" \
  -F "details=Colleague on the infra team. Works on vLLM stuff. Prefers oat milk lattes." \
  -F "images=@photo1.jpg" \
  -F "images=@photo2.jpg"
```

## Configure VisionClaw App

Add the following in `Secrets.swift` / `Secrets.kt` (and they will also appear in the in-app Settings screen):

```swift
// iOS Secrets.swift
static let personHost = "http://YOUR_HOST_IP"   // your host host IP or name
static let personPort = 8765
static let personToken = "your-optional-simple-token-here"
```

Same pattern on Android.

The app will only call this service when Gemini emits an `identify_person` tool call.

## System Prompt Guidance (already updated in the clients)

Gemini is told:

- Use `identify_person` (with a short context string) **only** for "who is this person?", name questions, "do I know them?", etc. while looking at someone.
- Use the normal `execute` tool for everything else (messages, search, lists, etc.).
- Speak the returned details naturally.
- If no match, say something graceful like "I don't recognize them from my private notes."

Because this is a **second** tool declaration alongside `execute`, the original behavior for all other requests is preserved.

## Frame Flow Details

- VisionClaw already throttles and JPEG-encodes frames (~1 fps, 50% quality) for Gemini.
- When the `identify_person` tool fires, the app re-uses the most recent frame it has in memory (the same one Gemini saw) and POSTs a fresh JPEG to `/v1/identify`.
- No extra camera work is needed. Latency is dominated by network (local network) + embedding + search (very fast for small personal gallery).

## Security / Privacy Notes (local network model)

- Run the server on your local network only.
- Bind with `--host 0.0.0.0` but rely on firewall rules / device authorization.
- Add a simple bearer token (same style as your OpenClaw gateway token) for belt-and-suspenders.
- All images and embeddings stay on your host machine. Nothing is sent to Google for the recognition step (Gemini only sees the frame for its own visual understanding).
- Consider running under a dedicated low-privilege user.

## Future Glasses (Meta Display, Rokid, etc.)

Because the recognition logic lives in a pure Python package with a tiny public surface (`Identifier`, `PersonStore`, protocols), you can:

1. In a new glasses bridge process: `pip install visionclaw-people[recognition]`
2. Import and call `Identifier().identify(jpeg_bytes_from_glasses_sdk)`
3. Return the structured result however that glasses platform wants it (local voice, HUD text, etc.).

No HTTP required in that path. The HTTP API in `api/` is just the adapter for the current VisionClaw + Gemini Live tool-calling model.

## Development

```bash
# Backend
uv run uvicorn api.main:app --reload --port 8765

# Frontend (once scaffolded)
cd web
npm install
npm run dev   # proxies /v1 to localhost:8765
```

After `npm run build`, the FastAPI app can optionally serve the built SPA from `web/dist` for a single-process deployment.

## Status

This is the dedicated private identity path for VisionClaw.

All other scenarios continue to work exactly as they do today.
