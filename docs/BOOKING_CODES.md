# Booking codes (owner only)

The page **Booking Codes** (menu: View more, Accumulator Lab) turns picks of the Accumulator Builder's pool into one booking
code, through the Manage Bet Codes API. Only one Google account, the owner's, can use it. The rest of the app stays as open as
it was, and the Personal and Pro passwords are unchanged.

A code only fills a betslip. The app never signs in to a bookmaker, stakes money or places a bet.

## Set it up from a phone

You need four things: a Google sign-in, a Manage Bet Codes key, a private booking record, and the app's Secrets. Keep the
values in Secrets only. This repository is public, so never put them in a file, an issue or a commit.

`YOUR-APP` below is the first part of your app's address, `https://YOUR-APP.streamlit.app`.

### 1. Google sign-in (free)

1. Open `https://console.cloud.google.com` in the browser, signed in with the account that will be the owner. Turn on
   **Desktop site** in the browser's menu if buttons are missing.
2. Make a project, for example "NBA Edge".
3. Search for **Google Auth Platform**, open it and press **Get started**. Give the app a name, choose **External**, and enter
   your email address where it asks for one.
4. Under **Audience**, leave the app in **Testing** and add your own address as a **test user**.
5. Under **Clients**, press **Create client** and choose **Web application**. Under **Authorized redirect URIs** add
   `https://YOUR-APP.streamlit.app/oauth2callback`.
6. Copy the **Client ID** and the **Client secret**.

### 2. Manage Bet Codes key

1. Open an account at `https://managebetcodes.app`, verify the email address and read the API terms, which must be accepted
   before a key can be made.
2. On the dashboard, open **API** and create a key. It is shown once.

### 3. The private booking record (free)

The app writes every paid request in a small file before it sends it, so that nothing is paid twice, even if the app restarts in
the middle. That file needs a place of its own that lasts: a private GitHub repository. Without it the page asks for no code.

1. On `https://github.com/new`, make a repository with a name like `nba-edge-booking-record`. Choose **Private**, turn on **Add a
   README**, and press **Create repository**. Put nothing else in it.
2. Open `https://github.com/settings/personal-access-tokens/new` (a fine-grained token). Give it a name and the longest
   **Expiration** you are happy with.
3. Under **Repository access** choose **Only select repositories** and pick only the new repository.
4. Under **Permissions**, add **Contents** and set it to **Read and write**. Leave everything else.
5. Press **Generate token** and copy it. It is shown once.

When the token expires, the page stops with a message. Make a new token and replace the old one in Secrets: the record stays.

### 4. The app's Secrets

On `https://share.streamlit.io`, open the app's menu (three dots), **Settings**, **Secrets**. Put the first four lines **above**
every line that starts with `[`, and the `[auth]` part at the very end. Leave everything that is there already.

```toml
BOOKING_OWNER_EMAIL = "you@example.com"      # the one Google account that may use the page
MBC_API_KEY = "<your Manage Bet Codes key>"
BOOKING_LEDGER_REPO = "your-github-name/nba-edge-booking-record"
BOOKING_LEDGER_TOKEN = "<the token for that repository only>"

[auth]
redirect_uri = "https://YOUR-APP.streamlit.app/oauth2callback"
cookie_secret = "<at least 32 random characters: letters and digits>"
client_id = "<Client ID from Google>"
client_secret = "<Client secret from Google>"
server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"
```

`cookie_secret` protects the sign-in. Make it long and random, use it nowhere else, and never copy one from a guide.

If something is missing or wrong, the page stays closed and names the setting, never its value.

The first time, the page asks you to press **Make the booking record**. While it does, it tries out that GitHub refuses outdated
changes, because the protection rests on that.

## Use it

1. Pick legs in the Accumulator Builder as always, then open **Booking Codes** and press **Sign in with Google**. Google brings
   you back to the start of the app; if it asks for the app's password again, enter it and open the page once more.
2. **Check selections** finds every pick at the bookmaker. This makes no code; it uses data lookups (see the costs below).
3. Compare each match, market and price with your pick.
4. Tick the box and press **Generate Booking Code**. This spends 2 credits. If the same picks already have a code, a second box
   asks whether you want to pay for another one.
5. Load the code in the bookmaker's app and compare everything again before you do anything with it.

If one pick is unclear, no code is made: remove that pick and check again. If any odds move after the check, no code is made.

## What it costs

Read on the provider's website on 2026-12-24. Prices can change: look at `https://managebetcodes.app/docs` before you pay.

| Plan | Price | Codes (2 credits each) | Data lookups |
|---|---|---|---|
| Free | ₦0 | 5 credits once, so 2 codes | 300 in 14 days, 100 a day at most |
| Developer | ₦4,999 a month | 1,000 credits a month, so 500 codes | 1 credit per 50 |
| Scale | ₦9,999 a month | 3,000 credits a month, so 1,500 codes | 1 credit per 50 |

A check uses 2 lookups per pick, or 3 when a team has to be looked for under a second name. Generating uses 1 more per pick,
because the odds are checked again first. A slip of 5 picks therefore takes about 15 lookups from check to code.

## What the provider's documentation says, and what it does not

Said there: 1xBet Ghana is listed as `onexbet_gh`, with search, resolve and booking switched on. Strict mode means that every
pick must resolve or no code is made. With `accept_odds_change: false` a moved price is refused, but only "beyond the
tolerance", and that tolerance is not given. The provider loads each code back before it calls it verified.

Not said there: that codes made for `onexbet_gh` load in the 1xBet **Ghana** app. The guide for 1xBet warns that codes from
sister sites often fail to load because promotions or regional markets differ. Test the first code before you rely on it.

The app therefore checks the odds itself right before it asks for the code, and refuses any difference at all.

No key was available when this was built, so nothing was tried against the live API. The app follows the documented field names
and refuses an answer that looks different. If the first check says "an answer the app can't read", the provider's real answers
differ from its documentation: no code was requested, and the app needs a small change.

## If the answer gets lost

If the provider does not answer in time, a code may or may not exist, and you may or may not have been charged. The app never
takes that for a failure. It marks the request as **Outcome unknown** and blocks those picks, on every device and after every
restart, until one of these happens:

* **Look up what happened** (free) finds the request at the provider, by its number or by the key it was sent with. If there is a
  code, the page shows it. If the provider says it failed, you can ask again.
* You end the block yourself, under **The look-up doesn't settle it**. That is possible from 10 minutes after the request. The app
  asks the provider once more first. Look at the history on your Manage Bet Codes dashboard before you do it: if the lost request
  did make a code, asking again pays a second time.

Nothing else ends a block: no waiting, no restart, no new check. Other picks are not blocked.

## How the record prevents a second charge

* **What counts as the same booking:** the bookmaker and the picks. The check, the provider's plan, the odds, the order and the
  time don't matter, because a new check would change them.
* **Written first:** right before a paid request the app saves "sending" in `booking-ledger.json`, and reads it back. If that can't
  be confirmed, no request is sent.
* **One winner:** GitHub replaces a file only for a writer that names the version it has read. Of two taps, tabs or processes one
  saves its entry; the other is refused, reads again and finds the entry.
* **If the app dies:** the entry still says "sending". After 4 minutes the page shows it as unknown. It blocks all along.
* **The provider's own lock:** the request carries an `Idempotency-Key` made from the booking and the number of the attempt, so it
  is the same from any process. The provider documents that it keeps such a key for 24 hours and does not run it twice.

The file holds, for each paid request: a fingerprint of the booking, the attempt's number, the bookmaker, the picks as text, the odds,
the time, the outcome, the code, the credits and the provider's numbers. It never holds the API key, a token, your email address or
anything about bets. You can read it, and so can anyone you add to the repository and anyone who has the token. It is not
encrypted. Every version stays in the repository's history. Once the file holds 300 requests, settled ones older than 30 days leave
it; an open one never does.

The app refuses a repository that is public, or that is the one with the app's own data. Streamlit's documentation says that
Community Cloud apps "do not guarantee the persistence of local file storage", so a file beside the app would not have worked.

What it can't prevent: a second charge after you end a block although a code existed; a charge for picks that differ by at least
one, which is another booking; and codes made outside the app. If the file is deleted, the page stops and asks you before it makes a
new one, because the old one may have held an open request.

## Where it is in the code

`nba_edge/booking/owner.py` (who), `client.py` (the six API calls), `workflow.py` (the rules), `ledger.py` (the lasting record) and
`app_pages/booking_codes.py` (the page). In `tests/test_booking_codes.py`, `tests/test_booking_ledger.py` and
`tests/test_booking_page.py` every call to the provider and to GitHub is mocked.
