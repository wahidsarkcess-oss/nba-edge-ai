# Run the data pipeline on your own computer (free)

The data pipeline normally runs on GitHub Actions. When the account's free Actions minutes are used up, GitHub
stops every run ("The job was not started because recent account payments have failed or your spending limit
needs to be increased") until the minutes reset on the 1st of the month. The same job can run on a Windows PC
with Docker Desktop instead, at no cost. The app on Streamlit does not change: it reads the same data store.

It runs while Docker Desktop is running and the computer is awake. Every 30 minutes it does whatever is due:
the daily run (predictions, first run after 10:00 US Eastern = 15:00 Ghana time), the daily report, pregame
odds checks and postgame results. If the computer was off, the next run catches up.

## Start (about 10 minutes, once)

1. Download the code: on GitHub, open the repository, **Code** -> **Download ZIP**, and unzip it, or
   `git pull` an existing copy. Open PowerShell in that folder.
2. Copy the settings file: `Copy-Item pipeline.env.example .env.pipeline`, then open `.env.pipeline` in Notepad.
3. Fill in `NBA_EDGE_STORAGE_TOKEN` with your fine-grained token that has **Contents: Read and write** on
   `nba-edge-ai` (the one saved as `NBA_EDGE_STORAGE_WRITE_TOKEN` in Streamlit). Optional: `NBA_EDGE_NTFY_TOPIC`,
   the same topic as the GitHub secret, for phone messages. Save. Never commit or share this file.
4. Start it: `docker compose -f compose.pipeline.yml up -d --build` (the first build downloads packages and takes a
   few minutes).
5. Watch the first run: `docker compose -f compose.pipeline.yml logs -f`. A good run ends with
   `pipeline run ended with exit code 0`. Press Ctrl+C to stop watching (the pipeline keeps running).

## Only one pipeline at a time

Each run downloads the data store, changes it and uploads it again, so two pipelines at once can overwrite each
other's work. Before GitHub's pipeline can run again (the 1st of the month, or after adding minutes), either
stop this one or turn GitHub's pipeline off:

- Stop this one: `docker compose -f compose.pipeline.yml down`
- Or keep this one and turn GitHub's off: GitHub -> **Actions** -> **Data pipeline** -> **...** ->
  **Disable workflow**, and disable the cron-job.org jobs (docs/EXTERNAL_SCHEDULER.md).

## Problems

- `Missing settings`: `.env.pipeline` is missing or the token line is empty.
- `state download failed ... 401` or `403`: the token expired or lacks Contents read and write on nba-edge-ai.
- Nothing new in the app: the app refreshes its copy of the data every 10 minutes; check the log for the
  `auto: due jobs -> run` line after 15:00 Ghana time.
