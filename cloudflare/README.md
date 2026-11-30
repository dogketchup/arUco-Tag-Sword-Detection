# Cloudflare tunnel (placeholder)

Exposes the tracker's web UI (`http://localhost:8080`) at a public hostname without opening ports.

**Token-based (docker compose):**
1. In Cloudflare Zero Trust, go to Networks → Tunnels → Create tunnel (choose Cloudflared) and copy the token.
2. Add a public hostname, e.g. `shinai.example.com`, with service `http://localhost:8080`.
3. Run `cp .env.example .env` and set `CLOUDFLARE_TUNNEL_TOKEN`.
4. Run `docker compose --profile tunnel up -d`. The line in `.env` must be exactly `CLOUDFLARE_TUNNEL_TOKEN=<token>`
   (not `CLOUDFLARE_TUNNEL: ...`, which leaves the token empty).
   With **Podman** (`podman compose` hands off to docker-compose), start the API socket first:
   `systemctl --user start podman.socket` (or `enable --now` to keep it). To run only the tunnel, without the tracker
   container (e.g. the tracker runs on the host via `make webserver`): `podman compose --profile tunnel up -d --no-deps cloudflared`.
   It is up when `podman logs <container>` shows 4 `Registered tunnel connection` lines.
   Shortcut: `make tunnel` does all of this (socket, token check, --no-deps, waits for the connections); `make tunnel-down`, `make tunnel-logs`.

**Locally managed:** use `cloudflare/config.yml`. The commands are at the top of the file.

**Protect it.** The page has judge Start/Stop/label and CSV controls and no login of its own. Add a
Cloudflare Access application (e.g. email one-time PIN) on the hostname before you share it.
`/tutorial` can be left public by giving it a separate Access policy with Bypass.

The MJPEG camera stream is 1280 px wide at up to 15 fps (~1–2 MB/s). Change it with `WebApp(jpeg_width=…, jpeg_fps=…)`
in `shinai/web/server.py` if bandwidth matters.
