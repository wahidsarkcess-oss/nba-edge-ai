# Booking codes (owner only)

The page **Booking Codes** (menu: View more, Accumulator Lab) turns picks of the Accumulator Builder's pool into one booking
code, through the Manage Bet Codes API. Only one Google account, the owner's, can use it. The rest of the app stays as open as
it was, and the Personal and Pro passwords are unchanged.

A code only fills a betslip. The app never signs in to a bookmaker, stakes money or places a bet.

## Set it up from a phone

You need three things: a Google sign-in, a Manage Bet Codes key, and the app's Secrets. Keep the values in Secrets only. The
repository is public, so never put them in a file, an issue or a commit.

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

### 3. The app's Secrets

On `https://share.streamlit.io`, open the app's menu (three dots), **Settings**, **Secrets**. Put the first two lines **above**
every line that starts with `[`, and the `[auth]` part at the very end. Leave everything that is there already.

```toml
BOOKING_OWNER_EMAIL = "you@example.com"      # the one Google account that may use the page
MBC_API_KEY = "<your Manage Bet Codes key>"

[auth]
redirect_uri = "https://YOUR-APP.streamlit.app/oauth2callback"
cookie_secret = "<at least 32 random characters: letters and digits>"
client_id = "<Client ID from Google>"
client_secret = "<Client secret from Google>"
server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"
```

`cookie_secret` protects the sign-in. Make it long and random, use it nowhere else, and never copy one from a guide.

If something is missing or wrong, the page stays closed and names the setting, never its value.

## Use it

1. Pick legs in the Accumulator Builder as always, then open **Booking Codes** and press **Sign in with Google**. Google brings
   you back to the start of the app; if it asks for the app's password again, enter it and open the page once more.
2. **Check selections** finds every pick at the bookmaker. This makes no code; it uses data lookups (see the costs below).
3. Compare each match, market and price with your pick.
4. Tick the box and press **Generate Booking Code**. This spends 2 credits.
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

If the provider does not answer in time, a code may or may not exist. The app says so, never asks again by itself, and blocks a
new request for the same picks until you have looked. If the provider gave the request a number, **Look up what happened** asks
for it, which is free. If not, look at the history on the Manage Bet Codes dashboard first.

Codes are shown until the app restarts or is updated, and they are not stored. Copy a code when you get it.

## Where it is in the code

`nba_edge/booking/owner.py` (who), `client.py` (the five API calls), `workflow.py` (the rules), `app_pages/booking_codes.py`
(the page), and `tests/test_booking_codes.py` and `tests/test_booking_page.py`, where every call to the provider is mocked.
