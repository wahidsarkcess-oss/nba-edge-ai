# Reliable pipeline timing with an external clock

GitHub delays or silently drops scheduled workflow runs under load (on Nov 29, 2026 it skipped every slot for
4.5 hours). Runs started through GitHub's **workflow dispatch API** start right away, so a free external cron
service that calls that API gives the pipeline dependable timing. Every run is `auto` and only does what is due,
so extra or overlapping runs are harmless (the workflow's concurrency group runs them one at a time).

About 5 minutes of setup.

## 1. A GitHub token that can only start this workflow

1. GitHub → your avatar → **Settings** → **Developer settings** → **Personal access tokens** →
   **Fine-grained tokens** → **Generate new token**.
2. Name: `nba-edge-ai pipeline clock`. Expiration: up to 1 year (set a reminder to renew it).
3. **Repository access** → *Only select repositories* → `nba-edge-ai`.
4. **Permissions** → *Repository permissions* → **Actions: Read and write**. Leave everything else at
   *No access* (Metadata: Read-only is added automatically).
5. **Generate token** and copy it (it is shown once). It can start workflows in this repository and nothing else.

## 2. The schedule on cron-job.org

1. Sign up at <https://cron-job.org> (free) and choose **Create cronjob**.
2. **URL**: `https://api.github.com/repos/wahidsarkcess-oss/nba-edge-ai/actions/workflows/pipeline.yml/dispatches`
3. **Advanced** tab:
   - Request method: **POST**
   - Headers:
     - `Accept: application/vnd.github+json`
     - `Authorization: Bearer <your token>`
     - `X-GitHub-Api-Version: 2022-11-28`
     - `Content-Type: application/json`
   - Request body: `{"ref":"main","inputs":{"job":"auto"}}`
   - Time zone: **UTC**
4. Create three jobs with the same request and these schedules (UTC). Together they are 12 runs a day, about
   740 billed minutes a month (each run bills 2 minutes). The 2,000 free minutes of a private repository are
   shared by every private repository on the account, so keep the clock at this size or smaller:

   | Job | Minutes | Hours (UTC) | Why |
   |---|---|---|---|
   | Game window | 7, 37 | 23, 0–3 | pregame re-checks, closing odds, line moves, results |
   | Morning message | 0 | 6 | the Risky Picks and tennis messages (sent by the first run from 6:00 on) |
   | Daily run | 7 | 15 | daily run (first run after 10:00 ET), and the second tennis message |

   Already have the Game window job? Adding 6 to its hours does the same as the Morning message job, with no token to
   copy.

   Don't run it every 15 minutes: in December 2026 a 15-minute clock (20 runs a night) plus the old 37-slot
   GitHub schedule used the account's whole monthly allowance by Dec 13. The pregame re-check looks 90 minutes
   ahead, so every 30 minutes still catches every game. GitHub's own schedule covers the report (13:07),
   early tipoffs (21:37) and late results (05:37) as a backup.

5. Use **Test run** on one job: GitHub answers **204 No Content** when it worked, and a run with the event
   `workflow_dispatch` appears under the repository's **Actions** tab.

## If a daily run is still missed

`.github/workflows/run-watch.yml` checks every hour from 16:23 to 22:23 UTC. When today's daily run has not started it
starts it and sends a phone message; if that does not work it says so and links to the page where you can start it by
hand. GitHub can delay or drop these checks too, so keep the 15:07 job above: it is the dependable one.

## Notes

- GitHub's own schedule in `.github/workflows/pipeline.yml` is down to 4 backup slots a day.
- When the month's free minutes run out, every run fails in a few seconds until the 1st. Pause the
  cron-job.org jobs until then to stop the failure emails; turn them back on after the reset.
- Check usage under GitHub **Settings → Billing → Usage** in the first week.
- To stop: disable the cron-job.org jobs, or revoke the token in GitHub (Fine-grained tokens → Revoke).
- A `401`/`403` answer means the token expired, was revoked, or lacks *Actions: Read and write*; `404` usually
  means a typo in the URL or that the token does not include this repository.
