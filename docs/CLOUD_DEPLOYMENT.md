# Cloud deployment (free, no credit card)

```
GitHub Actions (scheduled)          GitHub release "data-store" (private)        Streamlit Community Cloud
  nba_edge.cloud.job  ── pull ──▶    nba_edge.db.gz   models.tar.gz   ◀── pull ──  streamlit_app.py
  runs scheduler jobs ── push ──▶    logs.tar.gz                                    (read-only view)
  data: cdn.nba.com + ESPN
```

* **Collection** - `.github/workflows/pipeline.yml` runs the existing scheduler jobs (`nba_edge.scheduler_job`)
  whenever it is started. The external clock in `docs/EXTERNAL_SCHEDULER.md` starts it every 30 min through
  game hours (23:00-04:00 UTC); GitHub's own schedule adds 4 backup slots a day (13:07, 15:07, 21:37 and
  05:37 UTC) for the report, the daily run and late results. Each run is `auto`: it
  does whatever is due - the daily run once per US Eastern day (first run after 10:00 ET,
  `NBA_EDGE_DAILY_RUN_AFTER_ET`), the daily report once per day (after 08:00 ET, `NBA_EDGE_REPORT_AFTER_ET`),
  and the self-gating *cycle* (pregame re-check, pregame/closing odds, postgame results/settlement, health
  check) every time. GitHub delays or drops scheduled runs under load (in Nov 2026 it started roughly a quarter
  of them, often hours late), so nothing depends on one particular slot firing: the first run that starts
  catches up. Schedules fire only from the default branch. Each run bills 2 minutes, and the 2,000 free
  minutes a month are shared by every private repository on the account: the old 37-slot schedule plus a
  15-minute external clock used all of them by Dec 13, 2026. Check *Settings → Billing → Usage* after changes.
* **Data source** - stats.nba.com does not answer GitHub-hosted runners (verified: every request times out),
  so the cloud sets `NBA_EDGE_DATA_SOURCE=cdn`: schedule, results and player box scores come from cdn.nba.com
  (`nba_edge/ingestion/cdn_source.py`), imported through the normal CSV pipeline. Checked against stored
  stats.nba.com rows: every column identical for 80 team rows and 887 player rows except minutes on exact
  :30-second ties (stats.nba.com rounds those inconsistently; ±1 minute). The CDN serves the current season only;
  historical backfills still need stats.nba.com (run them on the PC). `auto` tries stats.nba.com first.
* **Storage** - `nba_edge/cloud/storage.py` keeps a consistent database snapshot, the active models (plus
  metadata of every version) and recent logs as assets of one release. A job never runs unless the database
  was downloaded, so an empty database cannot overwrite the stored one.
* **App** - Streamlit Community Cloud runs `streamlit_app.py`; with the storage secrets set it downloads the
  latest data at start and re-checks every 10 minutes (`nba_edge/cloud/app_sync.py`). Changes made in the app
  are not saved: the pipeline is the only writer. Training stays on the PC.

## One-time setup

1. **Seed the data store from the PC** (uploads the current database, models and logs; needs a token with
   *Contents: read and write* on this repository, e.g. `gh auth token` or a fine-grained token):

   ```powershell
   cd C:\Users\delln\nba-edge-ai
   $env:NBA_EDGE_STORAGE_REPO = "wahidsarkcess-oss/nba-edge-ai"
   $env:NBA_EDGE_STORAGE_TOKEN = "<token>"
   .\.venv\Scripts\python.exe -m nba_edge.cloud.storage push db models logs --create-release
   ```

2. **Merge `cloud-deploy` into `main`** so the scheduled workflow becomes active. Then run it once by hand:
   *Actions → Data pipeline → Run workflow → cycle*.
3. **Stop the Windows tasks** (`scripts\windows\uninstall_tasks.ps1`) once the cloud runs are healthy - two
   collectors would write two diverging databases. From then on, refresh the PC copy with
   `python -m nba_edge.cloud.storage pull` before using it locally.
4. **Read-only token for the app** - GitHub → Settings → Developer settings → Fine-grained tokens → new token,
   repository access: only this repository, permission *Contents: Read-only*.
5. **Deploy on Streamlit Community Cloud** (share.streamlit.io, sign in with GitHub, allow private repos):
   repository `wahidsarkcess-oss/nba-edge-ai`, branch `main`, file `streamlit_app.py`. Under *Advanced settings*
   pick the newest Python offered and add the secrets:

   ```toml
   NBA_EDGE_STORAGE_REPO = "wahidsarkcess-oss/nba-edge-ai"
   NBA_EDGE_STORAGE_TOKEN = "<read-only token from step 4>"
   ```

   Keep the app private (Settings → Sharing) so only you can open it.

   Optional app secrets (same *Secrets* box; never commit real values):

   ```toml
   NBA_EDGE_APP_PASSWORD = "<owner password>"        # opens the personal workspace (every page)
   NBA_EDGE_PRO_PASSWORD = "<different password>"    # opens NBA EDGE Pro: Match Centre, Performance Record, Team Insights
   NBA_EDGE_STORAGE_WRITE_TOKEN = "<write token>"    # saving accumulators and research notes
   ```

   With no password set the app has no gate (use only while the app is private). An empty or blank value counts as
   not set. If both passwords are the same, that password only opens Pro. The Pro password is shared by every Pro
   viewer: it is not an individual account. Changing it applies to new sessions only - a tab that is already signed
   in keeps access until it is closed or the app restarts (reboot the app to revoke everyone at once). See
   `nba_edge/access.py`.

   What is typed in that password box (`nba_edge/ui/password_gate.py`) is taken out of the session before it is compared,
   whether it is right or wrong, and compared once, however often *Enter* is tapped. The browser's field is empty as soon as the
   password was sent. The app writes it in no log, file, database or address and never sends it back to the browser. After a wrong
   password the session has to wait 2, 4, 8, 16, then 30 seconds; a password sent before that is not checked. The limits:

   * Whoever reloads the page starts without a wait, and no list of wrong tries is kept. So nobody can lock you out, but only
     long passwords keep strangers from guessing: four words or more, used nowhere else.
   * Both passwords stand in *Secrets* as plain text. Whoever can open the app's settings on Streamlit can read them.
   * Streamlit's web server holds the browser's last message, and so the password, until the next one comes. If you tap something
     else while the first page loads, or the connection drops just then, the browser sends the password once more. The app deletes
     that copy before it does anything else, but Streamlit holds the message until the page is there. Python can't wipe memory.
     No page shows any of this.

   The owner-only Booking Codes page has its own secrets (`BOOKING_OWNER_PASSWORD_HASH`, `MBC_API_KEY`, `BOOKING_LEDGER_REPO`
   and `BOOKING_LEDGER_TOKEN`) and keeps its record in a separate private repository, never in the data store: see
   `docs/BOOKING_CODES.md`. Without them that page stays closed and the rest of the app works as before.

## Day to day

* Status of the stored files: `python -m nba_edge.cloud.storage status`
* New model trained on the PC: pull first, train, then `python -m nba_edge.cloud.storage push models`
* Market champions (engine v2, e.g. the totals-only champion): after `markets promote --market ...` or
  `markets rollback --market ...` on the PC, publish the market registry with
  `python -m nba_edge.cloud.storage push market_models` (asset `market_models.tar.gz`). Scheduled jobs and the
  app pull it but never push it. It holds only the per-market pointers and the served market models; the
  moneyline/spread legacy champion stays in `models.tar.gz` and is not touched. The push refuses a registry
  whose served version has no model file. Without the asset every market falls back to the legacy model.
* **Totals rollback (cloud):** on the PC, `python -m nba_edge.cloud.storage pull market_models`, then
  `python -m nba_edge.ml.cli markets rollback --market total`, then `python -m nba_edge.cloud.storage push
  market_models`. The next job and the app serve totals from the legacy model again; recorded m001 rows stay
  (immutable) and remain labelled with their version.
* Run a job now: *Actions → Data pipeline → Run workflow* (choose the job).
* Failed or partial runs are marked in the Actions list; details are in the run log and in
  *Data Collection Monitor* / *Market Evidence → Evidence health* in the app.

## Updates

A commit on `main` reaches the app by itself. Streamlit Community Cloud replaces the app's files but keeps the running
process, in which modules that were already imported stay as they were. New pages could meet old
modules; if `streamlit_app.py` itself needed the new part, no page opened until a reboot.

`nba_edge/after_update.py` runs before anything else on every page load. When a file of the package has changed, it forgets
all of the package's modules and Streamlit's remembered results once, so the app starts from the new files as after a reboot.
Everyone stays signed in and keeps their picked legs, and nothing stored is touched; only the owner of the Booking Codes page has to
enter that page's password again. The first page after an update takes a few seconds longer. Only the log setup
(`nba_edge/utils/logging.py`) and Python packages from outside the app stay in memory until a real reboot.

## Backups

Every database upload also keeps one dated copy per UTC day on the release (`backup-YYYY-MM-DD.db.gz`,
last 14 days; `NBA_EDGE_BACKUP_KEEP_DAYS`). To roll back:
`python -m nba_edge.cloud.storage restore-backup 2026-11-19` (needs a token with write access).

## Phone notifications (ntfy)

Uses the ntfy protocol; the workflow sends to the NTF-AI app server (`NBA_EDGE_NTFY_SERVER: https://ntf-ai.app`,
change it to `https://ntfy.sh` for the plain ntfy app). Store the topic name as the repository secret
`NBA_EDGE_NTFY_TOPIC` (Settings → Secrets and variables → Actions). Messages carry the `agent` tag. The pipeline then sends
tonight's predictions after the daily run, yesterday's record after the daily report, and an urgent alert when a
job fails. Anyone who knows the topic name can read the messages - keep it random.

Each prediction shows its moneyline edge when odds exist: model probability minus the median no-vig market
probability (latest pre-tipoff price per bookmaker), with the best price and EV. To receive only value picks, add
the repository **variable** `NBA_EDGE_NTFY_MIN_EDGE_PP` (Settings → Secrets and variables → Actions → Variables; a secret with that name also works),
e.g. `3` for picks at least 3 percentage points above the market. Unset sends every prediction. The results message
also carries the running flat-stake moneyline record and closing-line value (see Markets → ROI & CLV).

On Mondays the report also sends a weekly summary of the previous Monday-Sunday: straight-up record, simulated
moneyline record and ROI (flat stakes), closing-line value, totals lean record, best call and worst miss.

**College basketball (and other leagues).** `nba_edge/leagues/` runs a separate, league-agnostic engine on
ESPN's public scoreboard: every pipeline run refreshes yesterday-to-tomorrow (results, fixtures, DraftKings odds),
settles finished games and predicts each game tipping off within 36 hours once (`league_predictions`, saved with
the price at that moment). The model is a ridge-fitted offense/defense team rating with home court; tuned on
2025-26 and tested on 2026-27 games (79% of winners, 67% when both teams have 5+ games; 60-80% confidence ran
6-8 points high). The first run backfills the previous and current season (~300 ESPN requests, a few minutes).
After the daily run a phone message lists today's games, and the results message adds the college record. Picks are in
**tracking mode**: no edge is claimed until the live record against DraftKings shows one. Leagues: repository variable
`NBA_EDGE_LEAGUES` (default `ncaab`; `none` turns it off). Backtests: `python -m nba_edge.leagues.cli backtest ncaab
--seasons 2026`.

*Over/Under first for college games* (`nba_edge/leagues/playable.py`). SportyBet locks the winner when one team is
almost sure to win, and those games were the surest picks of the message. So every college game with a bookmaker's
line also gets an Over/Under pick: the side of the model's projected total, 7 points on the safe side of the line
(148.5 gives Over 141.5 or Under 155.5), with the chance read from the line. On 6,960 games (November 2025 to
December 22 2026, each predicted from earlier games only) 66.6% of these picks landed. At the bookmaker's own line the
model's side landed 50%. The message lists the 12 clearest, then up to 8 winners with a price of at least 1.05, because
a lower or missing price means that SportyBet probably locks the winner. Today and More Leagues show the same picks,
Home's summary leaves locked winners out, and the Accumulator Builder lists them last with a note. Stored predictions are
unchanged. No over/under prices are stored, so no value is claimed.

*Over/Under legs in the Accumulator Builder.* The same picks are legs of the shared pool (`accumulator.pool`), one tap away
under "College Over/Under". They are about 66% likely each, below the Builder's usual minimum of 70%, so that tap also lowers
the minimum to 65% and the next one puts it back. One leg per game stays the rule: a game's winner and its Over/Under are
never combined. A saved leg keeps the line it was saved with and is settled at it, overtime included (exactly the line is
void), even if the bookmaker's line moves later. My Slips takes college legs too and names SportyBet's headings, seen in its
app on December 23 2026. The leg checks judge them by their own record. The AI System Operator lists them when college
basketball is named in the request; Mixed Accumulators use NBA and football only.

*What SportyBet showed for one college game* (New Mexico vs Boise State, December 23 2026). Its Over/Under list ran from
156.5 to 170.5, exactly 7 points each side of the middle line of 163.5. So the app's line is the last one on its side, and
it can be missing when SportyBet's middle line is not the app's bookmaker's; the pages and the phone message say to take
the nearest. The game was on a neutral court, and SportyBet had the two teams the other way round from ESPN. Its winner
buttons only say Home and Away, so for a college winner on a neutral court My Slips names the team first and says when its
button is Home.

**NHL.** Same daily cycle with a hockey model (`nba_edge/leagues/hockey.py`): shots-on-goal team ratings, goalie
save percentage shrunk toward the league (2,000 prior shots), the probable starting goalie from ESPN's scoreboard
(else the team's usual starter), expected goals scaled to league scoring (adds empty-net goals back) and a Poisson
win model with regulation ties split for overtime. A goals-only rating was near a coin flip (log loss 0.686); v2
was tuned on 2025-26 (0.683) and tested on 2026-27: log loss 0.668, 60.4% of winners (419 games). Game
summaries (shots, goalies) for finished games are fetched up to 400 per run, so the first-time backfill of ~3,200
games spreads over the first few runs. `NBA_EDGE_LEAGUES` defaults to `ncaab,nhl`.

**Spread and total picks.** Each game in the predictions message also lists the model's spread and total
side (from the stored score interval vs the bookmaker line with the largest edge), and the results message adds
their record ("Spread 3-8 · Totals 6-5"). In the first live weeks these picks were overconfident (spreads 47-55,
totals 29-34 at about 57% stated confidence), so by default they are *tracked*: listed without 🔥 and never
counted by `NBA_EDGE_NTFY_MIN_EDGE_PP`. Set `NBA_EDGE_NTFY_SPREAD_TOTAL` to `value` to rate them like moneyline
picks or `off` to hide them.

**Big disagreements are not value.** An edge above `NBA_EDGE_NTFY_MAX_EDGE_PP` points (default 10; `0` turns
the cap off) is shown as ⚠️ *Big disagreement* instead of 🔥, is not counted as a value bet and does not pass the
value-only filter. In the December 2026 review of live 2026-27 picks, edges of 10+ points went 4-10 (-7.1 units):
when the model and the bookmakers disagree that much, the model has mostly been wrong.

**Quiet hours.** Between 11 PM and 8 AM US Eastern (`NBA_EDGE_QUIET_HOURS`, whole hours as `START-END`, default
`23-8`; `off` turns it off) the phone stays quiet: pre-game updates and line-move alerts are skipped, since they are
stale by morning; settled-accumulator results and league data-health warnings are held (not marked as sent), so the
first run after quiet hours sends them. Job-failure alerts always go straight through, and the daily picks,
briefing, Goals and weekly messages are scheduled outside quiet hours anyway.

**Line-move alerts.** After each cycle job, games starting within 12 hours are checked: when the median no-vig
moneyline probability of the model's pick has moved at least 4 percentage points since the prediction (same
bookmakers, like for like), an alert says which way (📈 toward the pick, 📉 against it), the price change and the
edge left. One alert per game and direction. Change the threshold with the repository variable or secret
`NBA_EDGE_NTFY_LINE_MOVE_PP` (`0` turns the alerts off). Odds refresh on the monitor cadence, so a move shows up
at the next cycle after the odds are captured.

**Pregame re-check.** Predictions are saved up to days ahead and never change. Within 90 minutes of tipoff, the
cycle job refreshes the ESPN injury report and predicts each game again with the same model version (stored in
`pregame_updates`; the original prediction stays the scored record for the record, ROI, CLV and market evidence).
When the win probability of the original pick moves at least 3 points, or the pick flips, a ⚠️/🔄 alert lists the
change, who is newly out or back, and the new margin and total. Settings (repository variable or secret):
`NBA_EDGE_NTFY_PREGAME_PP` (alert threshold, `0` = no alerts) and `NBA_EDGE_PREGAME_MINUTES` (window, default 90).

**Morning briefing.** The daily report (about 8 AM ET) is one message: how yesterday's picks did (NBA game by
game, the Goals top picks, other leagues), the running moneyline record, and today's 3 most likely picks across
NBA (the scored prediction per game, with 🔥 when the moneyline edge is 3+ points) and the Goals top list. Ranked
by stated likelihood; NBA winner and soccer goals probabilities are different markets, so the list is a summary,
not a value ranking. The detailed NBA picks and Goals messages are unchanged. Set the repository variable
`NBA_EDGE_NTFY_BRIEFING` to `off` to get the NBA results message instead.

**Risky Picks.** The first run from 6:00 in Ghana (UTC) on sends that day's Risky Picks: up to ten football results at
odds of 2.50 or higher, numbered as on the page, each with its kick-off and what to search and tap on SportyBet. The
external clock has to start a run at 6:00 for this (`docs/EXTERNAL_SCHEDULER.md`); without one the message waits for
GitHub's own next run, which has come between 9:30 and 13:30. Picks that have started by then are left out, which is
also the case for matches before 6:00. The quiet hours do not hold this message (they follow US Eastern time). On a day
without picks a short message says why, from noon on. Sent once a day (`notification_log`, `risky:<date>`), and only
while football is on in `NBA_EDGE_LEAGUES`.

**Tennis.** Up to two messages a day with at most ten picks each, the surest first: 60% or more, worth 1.25 or more, with a
known start time before 6:00 the next morning in Ghana. The first run from 6:00 in Ghana on sends one, and the first run from
15:00 on sends the picks that were not in it, which are mostly night matches in Australia and Asia. Nothing is sent twice
(`notification_log`, `tennis:...`), and there is no message without a pick. The quiet hours do not hold them. The morning
briefing names yesterday's tennis record.

**Long messages.** A text of more than 2,500 bytes (more than four or five NBA games) goes out as up to six messages
with a number in front of the title: (1/3), (2/3), (3/3). A game is never cut in two. Part 1 is sent last, so that it is
on top of the phone's list. The reason for the size: an iPhone notification has room for 4 KB in all, title and links
included, and an ntfy server turns a text of more than 4,096 bytes into an attached file. An even longer text (a very
long error) stays one message.

**Tap to open the app.** Set the repository variable `NBA_EDGE_APP_URL` to the Streamlit app's address (e.g.
`https://your-app.streamlit.app`, Settings → Secrets and variables → Actions → Variables). Each phone message
then opens its page when tapped and shows an "Open in app" button: picks and pre-game updates → Match Centre,
results and the weekly summary → Performance Record, goals → Goals Screener, risky picks → Risky Picks, tennis → Tennis,
other leagues → More Leagues, a settled accumulator → Accumulator Builder, a saved slip close to winning → Live Slips,
line moves → Market Movement, job failures → Data Collection Monitor. With a password on the app, that page opens after
signing in. Not set (or not an http(s) address): messages are sent exactly as before, without a link.

## Totals & Spreads page

Markets → Totals & Spreads compares saved predictions with game totals (ESPN / DraftKings) and point spreads
(both odds feeds): model probability from the stored score interval, no-vig, EV and settled grading.

## Soccer goals screener

`NBA_EDGE_LEAGUES` defaults to `all`: college basketball, NHL, NFL and 28 soccer competitions (domestic leagues and,
screened separately, UEFA cups and the Nations League). Soccer competitions refresh every 6 hours; the first run
loads two seasons each (one ESPN request per month) and half-time scores are collected for first-half markets.
The **Goals Screener** page and one daily phone message cover Over 1.5 / 2.5, Under 3.5, BTTS and first-half
Over 0.5 (see `nba_edge/leagues/goals.py` for the method and its validation).

**Times.** Every page and phone message that lists games, football or NBA, shows their start in Ghana time (UTC), the
clock of SportyBet Ghana. "Today", each day's Top 10 and its record still follow the US Eastern day, as stored: 5:00 to
5:00 the next morning in Ghana (4:00 during US summer time), and the pages say so (`nba_edge/ui/ghana.py`).

## Tennis

Men's (ATP) and women's (WTA) singles from ESPN's free scoreboard, on their own page in the menu, on Today, in the search, in
the Accumulator Builder, in saved slips and Live Slips. Each player has a rating per surface that only knows earlier matches
(`nba_edge/leagues/tennis.py`). On all 15,541 matches of 2025 and 2026 the likelier player won 65%, and the picks of 60% or
more won 71%, as often as stated (`docs/audit/11_TENNIS.md`). The feed has no tennis odds, so nobody has checked whether these
picks beat a bookmaker: take one only when SportyBet pays more than its fair odds.

* Every pipeline run asks for the matches and results of both tours, and saves one prediction per match up to 36 hours before
  it starts. A match whose start time is not out yet is predicted on its day, and can go on a slip once the time is known.
* A match gets no pick while a player has fewer than 10 finished matches in two years, or is not known yet.
* If a player gives up, or a match is not played, the app counts the pick as void. SportyBet has its own rule for that, and
  its settlement decides.
* The AI System Operator does not build lists with tennis. It says where the picks are and how they have done.
* `NBA_EDGE_LEAGUES` turns the tours on and off as `atp` and `wta`; `all` includes them.

## From a pick to a slip, on a phone

**The bar at the bottom.** Home, Today (every sport on one page), Builder (with the number of picked legs), My Slips and
More. More is the Search page: with nothing typed it lists every page of the menu.

**One list of picked legs** (`nba_edge/ui/slip.py`). Home, Today, Picks, Best Markets, Goals Screener, Tennis, More Leagues,
Search, Match Centre, Daily Games, Price Check, Prediction Tracker and League Overview (its top pick) have an Add button for
each pick, and these pages, the Accumulator Builder and My Slips share the same legs. A pick gets a button only if the shared
pool (`accumulator.pool`) has exactly that side and line at 50% or more, the lowest the Builder can be set to. When the Builder
has another side or a lower chance, a line under the card says so: an NBA card shows the combined chance, the Builder the
model's own, and the two can pick different teams. Risky Picks has a button only where the app's own model gives a pick 50% or
more; most of its picks are below that, and the page says so once. Match Centre has none for viewers with the Pro password, who
have no Builder.

**From the legs to a booking code.** As soon as a picked leg can be in a code, a gold bar says "3 picks · Get a booking code" and
opens Booking Codes, on every page (`slip.booking_bar`). It is only a link: the owner's password, the check at the bookmaker, the
cost and the confirmation all stay on that page (`docs/BOOKING_CODES.md`). Codes cover football, the NBA and college
basketball. Legs of other sports are left out of the count ("3 of 5 picks") and named in the Builder and on Booking Codes.

**From a code to the bet.** A finished SportyBet code can be opened on SportyBet, saved in My Slips or sent by WhatsApp, with one tap
each. The buttons are only addresses that the user's own device opens (`open_code` and `send` in `nba_edge/ui/slip.py`, the text in
`nba_edge/share.py`): the app places and sends nothing. A slip that comes from Booking Codes is saved with the odds of the code, stands
first on My Slips until the page is left, and needs no typing. Every saved slip has a field for the stake, for when the bet is placed;
the app estimates the return with it. The Builder can send its legs by WhatsApp without a code.

The legs stay from page to page, whichever days the Builder's list shows. They also stay on the device for a month after the
last visit (Safari on an iPhone cuts such cookies to seven days), in one cookie (`edge_legs`) that holds only their keys and
kick-off times and drops a leg once its game has started. A phone and a computer each have their own. Nothing is stored in
the data store before "Save accumulator" is tapped.

**A month of football.** The Builder looks up to 30 days ahead. About once a day the data run stores the football fixtures
of the next month (`refresh_month` in `nba_edge/leagues/daily.py`, one or two ESPN requests per competition), without those
that have no fixed kick-off time yet. A fixture that ESPN has not listed for two days was moved or taken out; it is removed
and comes back with its new date. Only the goals markets reach that far. Match results, the other sports and every saved
prediction still start about 36 hours before kick-off. On past matches the goals estimates were as good three to four weeks
ahead as on the day before (`docs/audit/10_MONTH_AHEAD.md`).

**Smallest odds per pick.** The Builder starts at 1.25: Under 5.5 and Over 0.5 goals top almost every match, but pay about
1.03. A pick counts with the stored bookmaker price, or with its fair odds (1 divided by its chance) where there is none; for
football goals the lower of the two counts. "Any" shows everything as before. Mixed Accumulators has a switch for it, and Home
and the daily briefing list the strongest picks worth 1.25 or more. The number and the rule are `MIN_ODDS` and `worth` in
`nba_edge/accumulator.py`. The app has no SportyBet odds.

**The AI System Operator starts at 1.25 too** when a number of picks is asked for ("Give me 5 football legs for today"), judged
by the same rule. It keeps the system's own order and one pick per match, says in its reading of the request that 1.25 is the
default, and lists what was left out. What the user says comes first:

* "any odds" shows every pick, and so does a goals line named by itself ("over 0.5"). A minimum of the user's own counts
  instead of the default: "odds of at least 1.50", "1.50+", "not less than 1.50", "odds 1.25 to 1.60".
* Where 1.25 leaves little room beside another limit ("at least 85%", "maximum odds 1.35") it starts at 1.10, or without a
  minimum (`START_ODDS` in `system_operator/constraints.py`, `_start_odds` in `parser.py`).
* A football pick without a stored price counts with what its chance is worth when a number of picks with a minimum is asked
  for ("5 legs with odds of at least 1.25"). It is still shown without a price. A combined odds target, a maximum alone, an
  open search and NBA picks need a stored price, as before.
* A search without a number ("Show me football predictions today") still shows every qualifying prediction.

"Over/under", "overs" and "unders" mean every full-time goals line; "over/under 3.5" the sides of that line that are stored.
NBA points totals are not among the operator's predictions, and it says so. Every other market that the app does not have
(handicap, correct score, player props and more: `_UNSUPPORTED_MARKETS` in `parser.py`) is refused by name as well, never filled
with other picks. Markets can also be left out: "5 legs, no double chance".

**Ready requests.** The page starts with buttons such as "5 football legs today", "2 NBA legs tonight" and "10 odds"
(`system_operator/ready.py`). Each is an ordinary request and is offered only when the pool has enough picks for it at that
moment: for today, else for tomorrow, else for the next five days. A button never leads to an empty list.

**Talking about a list.** Under a list the operator takes changes in words or with a tap: "without Belgium", "replace number 3",
"2 more", "add Arsenal", "only wins", "tomorrow", "safer", "higher odds", "undo" (`system_operator/changes.py`). Fixed rules
read them, no AI service.

* Picks that still qualify stay, and the next ones in the system's own order take the free places. New ones are marked and named.
* Several wishes in one sentence are followed one after the other: all of them or none. What is not clear is asked about, with
  the answers as buttons, and the list stays as it was until then. "Number 3" is the third pick on the page. A change of more
  than 300 letters, or a request of more than 2,000, is not read: it asks for fewer words.
* What is said about a pick counts too. "Number 3 is locked", "SportyBet doesn't have Madrid" or "Madrid is too risky" brings another
  pick in its place, "NBA is too risky" leaves the NBA out, and "number 3 is good" changes nothing. "I'm not sure about Madrid" is asked
  about. "Everything except Belgium" leaves Belgium out; "nothing but Belgium" shows only Belgium. In a new request a remark like
  "5 legs, draws are locked" is asked about: say it as "without draws". The app can't see what SportyBet has closed.
* "Safer" raises the smallest chance of a pick (75%, 80%, 85%). "Higher odds" raises the smallest odds per pick (1.10, 1.25, 1.40,
  1.60), and never gives a list that is worth less than before. No chance is changed.
* The changes last as long as the visit. Nothing is saved; a saved request keeps its first text only.

**A list of some odds.** "10 odds" takes the first picks that qualify, in the system's own order, until together they are worth 10:
each with its stored price, or with 1 divided by its chance when it has none. It never searches for a better fit. NBA picks
without a stored price are left out.

**The time of day.** "This evening", "tonight", "after 6pm" or "between 3pm and 6pm", in Ghana time (`system_operator/hours.py`).
"Tonight" reaches to six in the morning, because American games start that late. The Builder has the four parts of the day as a
filter, "Kick-off, Ghana time" (`DAY_PARTS` in `nba_edge/accumulator.py`).

**College basketball in a request** is listed only when it is named: "5 college over/under picks". These picks start at a chance of
65%, as with the Builder's tap. College winners are listed only when they are named too, because SportyBet locks most of them.

**Teams and leagues in a request.** The operator reads them (`system_operator/names.py`): "5 Premier League legs", "Show me
Everton predictions", "Lakers picks", "Arsenal vs Chelsea", "5 legs from Spain", "3 Premier League and 2 La Liga legs", "10
football legs, no Bundesliga". It knows the football teams and competitions of `sportybet_names.py` under ESPN's and SportyBet's
names, the teams of the stored matches, the NBA teams, short forms and common nicknames. Only picks of what was named are shown.

* A league's name that several countries use means the usual one, and the answer says so ("Premier League" is England's; "Ghana
  Premier League" for the other). Without a usual one ("Super League"), or for a team's name that fits several ("Spurs"), it asks.
* A competition the app does not cover ("FA Cup") and a name it does not know are named back, with a suggestion for a misspelt
  one. No other picks are shown in their place.
* When nothing is there for a name, the answer says why: no match in these dates (with the next one), no saved prediction yet, or
  the most likely pick and the minimum that would show it.
* "How accurate are Premier League picks?" counts only the matches of what is named. Saved slips cannot be looked up by team or
  league; the answer says that the name was not used.
* A new nickname goes in `_TEAM_NAMES`, an ordinary word that is taken for a name in `_VOCAB`.

**The operator's list** has one row per pick, as in the Builder: the pick, its chance and the stored price (or "no stored
price"), then the match, its start in Ghana time and the league (`operator_picks` in `nba_edge/ui/cards.py`). A long search
shows the first 20 and 40 more with each tap. "All details as a table" below the rows holds every column of every pick: match,
pick and chance fit a phone without swiping, and what is only needed to trace a prediction (pool rank, prediction ID, source,
model version) comes last.

**From the operator to the Builder.** One tap under a list of up to 50 picks adds them to the Builder's legs (`put_all` in
`nba_edge/ui/slip.py`), by the rules of "Fill my slip": one per match, 50 legs at most, 50% or more, and no game that has
started. What stays out is listed with the reason. Legs from before stay, unless "Use only these" is tapped, and the last tap
can be undone. Picks that failed a check have no button. Nothing is saved: that is still done in the Builder.

**Fill my slip** (3, 5, 10, 20, 30 or 50 legs) takes the strong football favourites to win of the Builder's list (stored odds 1.10 to 1.49,
`STRONG` in `nba_edge/accumulator.py`) and then its most likely selections, one per match and from different leagues: the best of
each league, then each league's second best. It leaves out the college winners that SportyBet probably
locks, never removes a picked leg, and says so when the list has fewer. The chance on each button multiplies the stated
chances. Beside them the Builder says how often such football picks won on past matches.

**Long accumulators.** An accumulator holds up to 50 legs (`MAX_LEGS` in `nba_edge/ui/slip.py`, `constraints.py` of the operator
and `workflow.py` of Booking Codes). The booking service takes no more in one code, and SportyBet's help page for Nigeria names the
same number for one slip; for Ghana no official number was found, so the Builder asks you to check it. Of more than 20 legs the
Builder and My Slips show the first 20, and the others with a tap. A chance under 1% reads "1 in 808" (`chance()` in
`nba_edge/accumulator.py`): 50 legs of 80% each all win about once in 70,000 times. No expected value is shown for more than 20 legs,
because the small optimism of each leg would multiply up. If the browser has no room to keep all legs until the next visit, the
Builder says how many it keeps; a saved accumulator always has all of them.

**Live Slips** follows every saved slip that is still open, accumulators and booked SportyBet slips alike: the score of each
leg now and whether it is won, winning, not there yet or lost, and what it still needs ("1 more goal needed"). While the page
is open it asks ESPN's free scoreboard every 30 seconds, once per competition with a leg in play (`nba_edge/slip_live.py`). A
leg is called won or lost during the game only when nothing later can change that; a finished game is graded by the app's own
rules, football after 90 minutes. A college Over/Under is judged by the pace of the game so far, which says little early on,
and a tennis match by the sets and then by the games of the set being played. A lost slip leaves the page a day after the leg
that lost it, a won one a day after its last game. The page is linked from Home while a slip is open, from the Builder's "My
accumulators" and from My Slips, and it opens from the phone message about a slip that is close to winning. It only reads:
nothing is saved or sent, and SportyBet's settlement decides.

**Check a Slip** takes a slip from anywhere, pasted as text: a tip from WhatsApp, the picks of another AI, the app's own message.
`nba_edge/slip_text.py` reads it with fixed rules (no AI, no network), and a pick counts only if every word of it is understood:
"corners over 8.5" and "Arsenal over 1.5" are never taken for the goals of the match. `nba_edge/slip_check.py` then looks for both teams
among the stored matches and gives the number that the app already has: its own chance from the Builder's pool, or, where it has none,
what other bookmakers' stored odds stand for without their margin. A pick that it can't place has no number, and the page says why. Weak
is under 50%, risky under 70%; beside such a pick stands the app's stronger one for the same match, and the safer version of the slip can
go into the Builder. A booking code can't be looked into: the page only opens it on SportyBet. The text stays in the visit.

Two more parts of the page work with slips. **Long or short** splits the same picks and the same money into one, two, three or four slips
and into singles, and shows how likely each way is to bring something back, or more than it cost (`nba_edge/slip_split.py`). **Lost
slips** counts what the finished saved slips lost on: the kind of pick, the competition, the chance and the length, beside what the
chances let expect (`nba_edge/slip_losses.py`). Under ten picks it draws no conclusion. Both only count; nothing is predicted.

**Weekly betting limit** (My Slips). The user sets an amount, and the page adds up the stakes typed in on slips saved since Monday, Ghana
time. It says when 80% is reached, when a new stake goes over the limit, and when the limit was raised during the week. It never blocks
anything, and it knows only what is typed in there. The amounts are in `betting_limit.json`, kept like the saved slips
(`nba_edge/betting_limit.py`).

**Speed.** The pages share one football table and one pool of the next month (`goals` and `acc_pool` in
`nba_edge/ui/terminal_view.py`), each worked out at most once in ten minutes. The long list of names in the Builder's "Find a
leg by name" is only sent when it is opened: a tap on a phone sends less than before, also with a month of matches.

## Names as on SportyBet

Every game is shown with the home team first ("Boston Celtics vs Miami Heat"), also in the US sports, whose games are
stored as "MIA @ BOS"; scores, chances and odds stand in the same order. Saved slips, price checks and downloads keep
the stored text. The order and the full NBA names come from `home_first`, `home_score` and `nba` in
`nba_edge/sportybet_names.py`.

Match data comes from ESPN, which often names a club or competition differently from SportyBet. Pages and phone
messages show SportyBet's names from the list in `nba_edge/sportybet_names.py`; the database, saved slips and saved
price checks keep ESPN's. A club whose SportyBet name was never seen is shown with ESPN's name and the note "SportyBet
may write ... differently". To correct a name, edit its entry there (`ESPN = SportyBet`). The app never reads
SportyBet's site, so a new club or a renamed one has to be added by hand.
