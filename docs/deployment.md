# Deployment guide

MetaPerformanceAnalyzer is a **single-server application for one person or one trusted team**. One process serves the web app and the API and starts a worker process per job. There are no user accounts: everyone with the token sees and controls everything.

## On your own computer

```bash
pip install -e ".[boosting]"      # see the README for Windows and PyTorch
cd web && npm ci && npm run build && cd ..
mpa serve --static web/dist
```

No token is needed: the server only answers `127.0.0.1`.

## With Docker

```bash
export MPA_API_TOKEN=$(openssl rand -hex 24)
docker compose up -d --build
```

Open `http://localhost:8765`. The browser asks for a login: type any user name, and the token as the password. Scripts can send `Authorization: Bearer <token>`.

- All data lives in the `data` volume.
- PyTorch is not in the default image: `docker compose build --build-arg EXTRAS=boosting,postgres,torch`.
- Docker on a Mac cannot use the Apple GPU. Install natively for MPS.
- Measurements taken in a container describe that container, not the host.

## On the internet

Put an HTTPS proxy in front. With [Caddy](https://caddyserver.com), which gets certificates by itself, the whole configuration is:

```text
mpa.example.com {
    reverse_proxy 127.0.0.1:8765
}
```

Then start the app with `MPA_ALLOWED_HOSTS='["mpa.example.com"]'`. The proxy must pass the original `Host` header (Caddy does; nginx needs `proxy_set_header Host $host;`, plus `proxy_buffering off;` for live job updates and a larger `client_max_body_size` for uploads).

Give the server enough memory for `MPA_MAX_CONCURRENT_JOBS` × `MPA_JOB_MEMORY_LIMIT_MB`.

## Settings

Set these as environment variables or in a `.env` file. [.env.example](../.env.example) lists them all.

| Variable | Default | Meaning |
|---|---|---|
| `MPA_MODE` | `local` | `hosted` requires a token and disables pickle uploads. The Docker image uses `hosted`. |
| `MPA_API_TOKEN` | none | At least 16 characters |
| `MPA_ALLOWED_HOSTS` | localhost | JSON list of host names the server answers to |
| `MPA_HOME` | `~/.mpa` | Database, datasets, models and job files |
| `MPA_DATABASE_URL` | SQLite in `MPA_HOME` | For Postgres: `postgresql+psycopg://user:password@host:5432/mpa` (`pip install ".[postgres]"`) |

SQLite is enough for the intended use. Postgres is supported (the API tests run on it) but does not allow several servers: files and the job queue belong to one server, and a second one on the same `MPA_HOME` refuses to start.

## Operating it

- **Health:** `GET /api/v1/system/health` needs no token. It checks the database and reports the number of active jobs.
- **Logs:** one JSON object per line on stderr, with a request id that also appears in error responses.
- **Backup:** stop the server and copy `MPA_HOME`. With Docker: `docker compose stop && docker run --rm -v <project>_data:/data -v "$PWD":/backup busybox tar czf /backup/mpa.tgz /data`. Back up Postgres separately if you use it.
- **Upgrade:** back up, update the code, restart. Database migrations run at start-up.
- **Restart:** queued jobs continue afterwards. Running jobs are stopped; runs with checkpoints can be resumed from the job page.
- **Disk space:** deleting an experiment removes its job files; deleting a model removes its trained versions.
