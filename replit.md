# PixelHumanizr Ultra

Advanced pixel art humanizer that transforms AI-generated sprites into convincingly hand-crafted pixel art that evades AI detectors, using a 7-pass image processing pipeline.

## Run & Operate

- `python artifacts/api-server/app.py` — run the Python Flask API (port via $PORT env)
- `pnpm --filter @workspace/pixel-humanizr run dev` — run the React frontend
- `pnpm --filter @workspace/api-spec run codegen` — regenerate API hooks and Zod schemas
- `pnpm --filter @workspace/db run push` — push DB schema changes (dev only)
- Required env: `DATABASE_URL` — Postgres connection string

## Stack

- pnpm workspaces, Node.js 24, TypeScript 5.9
- **API**: Python 3 + Flask (replaces the default Express api-server)
- **Image processing**: Pillow, NumPy, OpenCV (headless), scikit-image, scipy
- **DB**: PostgreSQL + psycopg2 (Python-side); Drizzle ORM (TypeScript schema reference)
- **Frontend**: React + Vite + Tailwind (retro CRT dark theme, Space Mono font)
- API codegen: Orval (from OpenAPI spec)

## Where things live

- `artifacts/api-server/app.py` — Flask app, all API routes
- `artifacts/api-server/humanizer.py` — 7-pass humanization pipeline
- `artifacts/api-server/requirements.txt` — Python dependencies
- `artifacts/pixel-humanizr/src/` — React frontend
- `lib/api-spec/openapi.yaml` — API contract (source of truth)
- `lib/db/src/schema/gallery.ts` — Drizzle gallery schema (table created by Python on startup)

## Humanization Pipeline

1. Metadata & signature removal (strip EXIF, PNG tEXt/iTXt/zTXt chunks)
2. Frequency domain analysis (FFT → suppress AI grid artifact frequencies)
3. Targeted edge humanization (Canny/Sobel + controlled jitter with Gaussian falloff)
4. Per-region pixel replacement (Bayer dithering, HSV noise, human error injection)
5. Symmetry & repetition breaker (auto-correlation + micro-imperfections)
6. Global consistency passes (palette quantise/re-expand, selective area reprocessing)
7. Post-processing (optional texture overlay, varied PNG compression)

## Architecture decisions

- Python Flask replaces Node.js Express for the API server because image processing libs (OpenCV, scikit-image, scipy) are Python-native.
- Gallery items store base64 PNG directly in PostgreSQL (pixel art is small: 32×256px).
- Humanization runs in a background thread; frontend polls `/api/jobs/{id}` every second.
- Images are transmitted as base64 JSON (not multipart) — pixel art is always small enough.

## User preferences

_Populate as you build — explicit user instructions worth remembering across sessions._

## Gotchas

- Python packages installed via Replit's `installLanguagePackages` — do NOT use bare `pip install`.
- Flask CWD when run is `artifacts/api-server/` — use relative paths in `app.py`.
- The `lib/db` schema is TypeScript-only; the actual `gallery_items` table is created by `init_db()` in `app.py`.
