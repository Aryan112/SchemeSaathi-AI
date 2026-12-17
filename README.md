# SchemeSaathi AI

Independent portfolio project for discovering Indian public-benefit schemes and
government recruitment notices. Browse opportunities, check possible matches,
save records, track applications, or search the reviewed catalog semantically.
Gemini answers are grounded in retrieved records and require sign-in. The
service does not submit applications and is not affiliated with the government.

## Architecture

- Frontend: HTML, CSS and JavaScript, served by FastAPI.
- Catalog: read-only, reviewed JSON snapshot exported from the local SQLite
  catalog. Eligibility and deadline status are computed with saved notice data.
- Semantic retrieval: all-MiniLM-L6-v2 in quantized ONNX Runtime; masked mean
  pooling, normalized 384-dimensional vectors, exact cosine search with
  record-level deduplication. No PyTorch or Chroma in the hosting runtime.
- RAG generation: Gemini API only when explicitly requested. Retrieved source
  record IDs are validated; links come directly from the public data.
- Persistent Neon PostgreSQL: accounts, hashed sessions, saves, tracker updates
  and atomic shared/per-user Gemini attempt caps. Existing local accounts are
  not automatically migrated.
- Notice monitor: GitHub Actions checks official directories and produces
  review artifacts; it never automatically publishes scraped data.

## Deploy (Render Free)

The included render.yaml selects the free web service in Ohio, near the
existing Neon database. Add your DATABASE_URL and GOOGLE_API_KEY as private
Render environment variables, not in this repository. Configure GEMINI_MODEL
to match your working Google AI Studio model. The default app-wide cap is 20
Gemini attempts per India calendar day, with 4 per account. Provider quotas
may be lower. Set AI_DAILY_LIMIT to 0 to turn generated responses off.

Build command:

    python -m pip install -r requirements.txt && python -m scheme_ai.build_index

Start command:

    uvicorn cloud.server:app --host 0.0.0.0 --port $PORT --workers 1 --no-access-log

Health check: /health. No persistent hosting disk is required. The public
catalog, model and vector index are part of the build, and account state lives
in PostgreSQL. Render free instances may sleep after idle periods; the next
request can require a cold start. The small model is selected by CPU
architecture; generated .runtime files must not be committed.

## Tests

    python -m unittest scheme_ai.test_logic scheme_ai.test_recommend scheme_ai.test_dense cloud.test_staging -v

These tests simulate the database and generation service. The build script
additionally runs real local embedding inference without making a Gemini call.
Actual hosted memory usage and PostgreSQL latency must be verified after
deployment. This demo uses password hashing, verified TLS, expiring sessions,
origin checks and usage caps, but it does not include verified email or account
recovery and is not a production security audit. Use unique demo passwords.

## Catalog and updates

The data is an approved snapshot, not a live feed and not a comprehensive list
of Indian vacancies or government schemes. Some entries contain only summaries
or incomplete official details. Eligibility, numbers and application deadlines
must be confirmed with the official issuing authority. Source URLs and
verification dates are retained with records. Review official notice-monitor
artifacts on GitHub; apply verified updates using the separate local authoring
project and rebuild the exported catalog.

## Model and service references

- https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
  (Apache-2.0; quantized ONNX artifacts are downloaded from a pinned revision)
- https://render.com/docs/deploy-fastapi
- https://render.com/docs/free
- https://neon.com/docs/connect/connect-from-any-app
