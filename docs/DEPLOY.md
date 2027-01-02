# Deploying inkwell to the internet

This is everything needed to take inkwell from `127.0.0.1:8020` to a public
hostname — except pressing the final button. DNS, the domain, the TLS
certificate, and the choice of secret are yours; this document covers the rest.

Read this first: **inkwell is a CPU-bound, single-user story app.** One
generation runs at a time (later requests get HTTP 409). At ~25 tok/s on an
8-core machine a 150-token story takes ~9 s. Do not put it behind a load
balancer with multiple replicas — it is intentionally one warm process.

---

## 1. What ships in the box

| Layer | Behavior |
|---|---|
| TLS | **Not in the app.** Terminated by the reverse proxy (Caddy/nginx). |
| Security headers | `Content-Security-Policy`, `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy`, `Permissions-Policy` — set on every response, SSE included. |
| Host allow-list | `INKWELL_ALLOWED_HOSTS` — requests with any other `Host` header get 400. Empty = allow any (dev default). |
| Rate limiting | Fixed window per client IP. `/api/generate`: 30 req / 60 s (configurable). Other `/api/*`: 4× that. Exceeding → 429 + `Retry-After`. In-memory; resets on restart. |
| Auth (optional, app-level) | `INKWELL_API_TOKEN` set ⇒ every `/api/*` except `/api/health` requires `Authorization: Bearer <token>`. Compared with `hmac.compare_digest`. The web UI accepts the token once as `?token=…`, keeps it in `sessionStorage`, strips it from the URL. |
| Health check | `GET /healthz` (unauthenticated, for proxies/load balancers). `GET /api/health` does the same inside the API namespace. |
| Concurrency | One generation at a time; `409` while busy. `POST /api/cancel` stops the current tale. |
| Secrets | None in the image. The checkpoint is mounted read-only at runtime. |

What is deliberately **not** here: user accounts, persistent storage,
per-user quotas, request logging of prompt content, moderation. If you need
those, this is the wrong app — fork it.

## 2. Environment variables

| Env var | Default | Meaning |
|---|---|---|
| `HOST` / `PORT` (run.sh) or `--host/--port` | `127.0.0.1` / `8020` | Bind address. `run.sh` warns loudly if you bind `0.0.0.0` without a token. |
| `OPEN` (run.sh) | `1` | `xdg-open` inkwell on start. Set `OPEN=0` on a server. |
| `INKWELL_API_TOKEN` | unset | Bearer gate for `/api/*` (except `/api/health`). Strongly recommended when reachable beyond localhost. |
| `INKWELL_RATE_LIMIT` | `30` | `/api/generate` calls per window per client IP. |
| `INKWELL_RATE_WINDOW` | `60` | Window length in seconds. |
| `INKWELL_ALLOWED_HOSTS` | unset (allow any) | Comma-separated `Host` allow-list, e.g. `inkwell.example.com`. |
| `INKWELL_CHECKPOINT_DIR` | repo root | Directory containing `best.pt` (and optionally `model.pt`). |
| `INKWELL_TOKENIZER_DIR` | unset | Override the vendored tokenizer location. Rarely needed. |

Generate a token: `head -c 32 /dev/urandom | base64`.

## 3. Recommended shape (single VPS)

```
internet → Caddy (443, auto-TLS) → 127.0.0.1:8020 → inkwell (Docker or systemd)
```

### 3a. Caddy (simplest, automatic HTTPS)

`/etc/caddy/Caddyfile`:

```caddyfile
inkwell.example.com {
    # basic auth for the UI; credentials are bcrypt hashes
    basic_auth {
        me {$CADDY_BASIC_AUTH_HASH}
    }
    reverse_proxy 127.0.0.1:8020 {
        flush_interval -1          # stream SSE immediately
    }
}
```

`CADDY_BASIC_AUTH_HASH` comes from `caddy hash-password`. Point a DNS A/AAAA
record at the VPS, `systemctl reload caddy`, done — the UI works untouched.

**Option B (token instead of basic auth):** drop `basic_auth`, set
`INKWELL_API_TOKEN=<token>` on inkwell, and give the URL as
`https://inkwell.example.com/?token=<token>` — inkwell stores it for the
session. Good for API-style sharing, weaker than basic auth for browsers
(token lives in browser storage).

### 3b. nginx

```nginx
server {
    listen 443 ssl;
    server_name inkwell.example.com;
    # ssl_certificate / ssl_certificate_key — use certbot (Let's Encrypt):
    #   certbot --nginx -d inkwell.example.com

    location / {
        auth_basic "tinytale";
        auth_basic_user_file /etc/nginx/.htpasswd;   # htpasswd -c …
        proxy_pass http://127.0.0.1:8020;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_buffering off;          # SSE streams token-by-token
        proxy_read_timeout 600s;
    }
}
```

Set `INKWELL_ALLOWED_HOSTS=inkwell.example.com` whenever the proxy terminates
TLS, so direct requests to `:8020` bypassing the proxy cannot spoof `Host`.

## 4. Docker

From the repo root (best.pt stays on the host, mounted read-only):

```bash
docker build -t inkwell .
docker run --rm -d --name inkwell \
  -p 127.0.0.1:8020:8020 \
  -v "$PWD:/models:ro" -e INKWELL_CHECKPOINT_DIR=/models \
  -e INKWELL_ALLOWED_HOSTS=inkwell.example.com \
  -e INKWELL_API_TOKEN="$(head -c 32 /dev/urandom | base64)" \
  --restart unless-stopped \
  inkwell
curl http://127.0.0.1:8020/healthz    # → {"ok":true}
```

Or `docker compose -f docker-compose.example.yml up --build` (localhost-only
by default, `read_only` FS, tmpfs for /tmp).

The image is `python:3.12-slim` + CPU torch; non-root user; nothing secret
inside; checkpoint never baked in. Expect ~1.3 GB RSS once warm.

## 5. systemd (no Docker)

```ini
# /etc/systemd/system/inkwell.service
[Unit]
Description=inkwell, the tinytale writing room
After=network.target

[Service]
Type=simple
WorkingDirectory=/opt/tinytale/inkwell
Environment=INKWELL_CHECKPOINT_DIR=/opt/tinytale
Environment=INKWELL_API_TOKEN=change-me
Environment=INKWELL_ALLOWED_HOSTS=inkwell.example.com
Environment=OPEN=0
ExecStart=/opt/tinytale/inkwell/.venv/bin/python -m uvicorn server.main:app --host 127.0.0.1 --port 8020
Restart=on-failure
RestartSec=3

[Install]
WantedBy=multi-user.target
```

`systemctl enable --now inkwell`, then put Caddy/nginx in front.

## 6. Pre-flight checklist

- [ ] `best.pt` in place, `curl …/healthz` → `{"ok":true}`
- [ ] TLS reachable from outside; HTTP→HTTPS redirect works
- [ ] Without credentials, the site asks for auth or `/api/*` answers 401
- [ ] With credentials, a full story streams to completion
- [ ] Rate limit returns 429 + `Retry-After` after the burst
- [ ] Proxy buffers nothing (`proxy_buffering off` / `flush_interval -1`)
- [ ] `INKWELL_ALLOWED_HOSTS` set to your real hostname
- [ ] `.venv`, token, and checkpoint never committed to git (already gitignored: `*.pt`, `.venv/`)

## 7. Operating notes & honest limits

- **CPU only.** No GPU is required; a $5 VPS with 2 vCPU works but yields ~1 tok/s/core.
- **One tale at a time.** The second visitor waits or gets 409. For a public demo, say so on the page.
- **Rate limiting is per-process and in-memory.** Restarts reset it; horizontal scaling breaks it — don't scale horizontally.
- **No prompt logging** anywhere in the app; your proxy decides what gets logged.
- **Content.** Corpus is public-domain fairy tales; output can be saccharine, repetitive, occasionally archaic or nonsensical. It is an experiment, not an assistant.
- **Backups.** The only state that matters is `best.pt` (+ `best.meta.json`). Back those up; everything else is rebuildable from the repo.
- **Updates.** Pull, rebuild/restart, re-run `python3 -m unittest` and a smoke generation. Keep `eval/v1_baseline.json` for regression comparison.

## 8. Going further (not done yet — deliberately)

- Per-user accounts & quotas, prompt moderation, structured logging/metrics,
  horizontal scaling with a shared rate-limit store, GPU batching.
- If you want any of these, treat it as a separate project; the current
  design optimizes for "one author, one small VPS, public-but-private".
