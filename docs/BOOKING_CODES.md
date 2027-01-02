# Booking codes (owner only)

The page **Booking Codes** turns picks of the Accumulator Builder's pool into one booking code for **SportyBet Ghana** or
**1xBet Ghana**, through the Manage Bet Codes API. It has a password of its own, the owner's, and shows nothing without it. The rest of
the app stays as open as it was, and the Personal and Pro passwords are unchanged.

You get there from every page: as soon as something is picked, a gold bar says "3 picks · Get a booking code", on a phone right above
the tabs. The page is also the first tile under **Go to** on Home, and in the menu under View more, Accumulator Lab.

A code only fills a betslip. The app never signs in to a bookmaker, stakes money or places a bet.

## Set it up

You need four things: the owner's password, a Manage Bet Codes key, a private booking record, and the app's Secrets. The first
one needs a computer, once, for a few minutes. The rest works on a phone too. None of the set-up needs a Google Cloud project or
a payment card.

Keep the values in Secrets only. This repository is public, so never put them in a file, an issue or a commit, and never send them
in a chat or a screenshot.

### 1. The owner's password

The app never gets the password itself, only a **hash**: a long line worked out from it, which can check the password but can't be
turned back into it. You make that line on your own computer.

1. Think of a password that you use nowhere else, with at least 15 characters. Four or five random words are good, for example
   words from five random pages of a book. Keep it in your password manager.
2. On the computer that has the project, open PowerShell and run these lines, one after the other:

   ```powershell
   cd C:\Users\delln\nba-edge-ai
   .\.venv\Scripts\Activate.ps1
   git pull
   python -m pip install argon2-cffi==25.1.0
   python scripts/booking_password_hash.py
   ```

3. Type the password twice. Nothing shows while you type. The script then puts one line on the clipboard,
   `BOOKING_OWNER_PASSWORD_HASH = "..."`. It shows neither the password nor the line, saves nothing and sends nothing.
4. Paste the line into the app's Secrets right away (part 4 below), and copy some other word afterwards. If Windows keeps a
   clipboard history (Windows key and V), delete the line there too.

Any other computer with Python works as well: `scripts/booking_password_hash.py` needs nothing else of the project.

Treat the hash like the password. Whoever has it can try out passwords on a fast computer of their own, without the waits the app
makes them take. Never let a website make it for you: that website would see your password.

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

On `https://share.streamlit.io`, open the app's menu (three dots), **Settings**, **Secrets**. Put these four lines **above** every
line that starts with `[`. Leave everything that is there already, and press **Save**.

```toml
BOOKING_OWNER_PASSWORD_HASH = "$argon2id$..."      # the whole line from part 1, pasted as it is
MBC_API_KEY = "<your Manage Bet Codes key>"
BOOKING_LEDGER_REPO = "your-github-name/nba-edge-booking-record"
BOOKING_LEDGER_TOKEN = "<the token for that repository only>"
```

The page needs nothing else. `BOOKING_OWNER_EMAIL` and an `[auth]` part (`redirect_uri`, `cookie_secret`, `client_id`,
`client_secret`, `server_metadata_url`) belonged to the Google sign-in that this password replaces. The app no longer reads
them, so you can delete them.

If something is missing or wrong, the page stays closed and names the setting, never its value. If it says that the `argon2-cffi`
package is not installed yet, wait a few minutes: Streamlit installs it by itself after the update. If the message stays, reboot the
app once (menu with the three dots, **Reboot**).

The first time, the page asks you to press **Make the booking record**. While it does, it tries out that GitHub refuses outdated
changes, because the protection rests on that.

## Use it

1. Tap **Add** under a prediction on any page, or fill a slip in the Accumulator Builder. Then tap **Get a booking code** in the gold
   bar, enter the owner's password and press **Sign in**. Your picks are chosen already.
2. Find more matches, or start here with nothing picked (see "Find a match" below), and tap **Add** beside them.
3. Choose the bookmaker: **SportyBet Ghana** or **1xBet Ghana**. A code is good for that one only.
4. **Check selections** finds every pick at that bookmaker. This makes no code; it uses data lookups (see the costs below).
5. Compare each match, market and price with your pick.
6. Tick the box and press **Generate Booking Code**. This spends 2 credits. If the same picks already have a code for this bookmaker, a
   second box asks whether you want to pay for another one.
7. Load the code in the bookmaker's app and compare everything again before you do anything with it. For SportyBet Ghana a button opens
   it there: see "Go on with a code" below.

If one pick is unclear, no code is made: remove that pick and check again. If any odds move after the check, no code is made.

Everything after the choice belongs to that bookmaker: the matches and prices, the check, your tick, the code, and also a block after a lost
answer. If you switch, check the selections again. Your picks stay the same. The page remembers the choice until you sign out or reload it.

### Go on with a code

A finished code has buttons under it. None of them costs anything, asks the provider for anything or places a bet.

* **Open on SportyBet** (SportyBet Ghana) opens SportyBet on your device, with the code in the address. Nobody has confirmed yet that the
  betslip fills in by itself then. If it stays empty, paste the code there as before. For 1xBet Ghana no such address is known.
* **Save in My Slips** (SportyBet Ghana) saves the slip with its code and its odds, and shows it at the top of My Slips. From then on you can
  follow it on **Live Slips**, and you get a phone message when it is settled. A second tap saves nothing twice. The button is there until
  a match of the slip starts or one of its picks leaves the app's list, also after a reload.
* **WhatsApp** opens WhatsApp with a message that holds the code, SportyBet's address for it, the picks and the odds. You choose the chat and
  send it yourself. The app sends nothing, and it doesn't learn whether you did or to whom.

If the provider has not verified a code, or there is a warning about it, only **Open on SportyBet** is left, so that you can compare the picks
there. My Slips has the same buttons for every saved slip, and a field for **Your stake** once the bet is placed. The Accumulator Builder has
a **WhatsApp** button too: its message holds the picks with their kick-offs and the app's chance for all of them, without a code.

### See how many credits and lookups you have left

At the top of the page, under **Credits and lookups**, tap **Show what is left**. That asks Manage Bet Codes once and costs nothing. The
button is called **Refresh** then. The app never asks by itself, so the numbers are from the time that stands below them. If you have asked
for a code since then, the page says so.

* **Credits left:** how many you have and for how many codes that is enough, also whether they are the free ones, which are given only once,
  or those of a plan, which are new at midnight, Ghana time.
* **Data lookups left**, with the free plan: what your checks use. The page says how many of the 300 are left, until which day, and how many
  you can use on one day at most. When they are used up or their 14 days are over, it says that a check needs a plan.
* **Data lookups**, without "left", with Starter, Pro or Tipster: how many your plan allows a day and a month. The provider doesn't tell how
  many of them are used or left. So the app counts what it asks for itself: "about 120 used today, counted by this app". See "How the app
  saves and counts lookups" below.
* **API plan credits:** only if you have some, with the Developer or the Scale plan. Nobody has seen yet how the provider tells the lookups
  of those plans, so the app shows some of the provider's own figures under the provider's own names and works nothing out.
* **All figures of Manage Bet Codes:** this list opens with a tap. It has everything the provider told about your plan and its limits, the
  lookups and the credits. How many lookups you have used today isn't in it, because the provider doesn't tell it.

**Not available** means that the provider didn't tell it, or not as documented. The small print then names what is missing.

The provider's answer also has your name, a part of your email address, how your keys begin, and your last charges. The app drops all of
that unread: it reaches neither the page nor the booking record.

### Find a match

The list holds every match of the Accumulator Builder's pool that has not started, with all its picks of 50% or more, the soonest
match first. Nothing in it is new: they are the predictions the app has already made.

* **Search** for a team, a match, a competition, a sport or a pick: "Arsenal", "Celtics vs Knicks", "Premier League", "over 2.5".
  Capitals and accents don't matter, and both the names the app shows and the ones it stores are found. A side and its line are
  looked for in the picks only: "under 2.5" does not list an Over 2.5 of Sunderland. You can add a team: "sunderland under 3.5".
* **Days:** Today, Next 3 days, Next 7 days or All available. Today is the first of these days. Days and kick-offs are in Ghana time.
* **Sport and competitions:** only what the pool holds right now is offered. You can choose several competitions.
* **Pages:** 40, 80 or 120 matches on a page, with a page switch under the list. A new search or filter starts at page 1.
* **Add** opens a menu if a match has several picks. A code can hold one pick per match, so another pick of the same match takes the
  place of the first, and 50 picks at most. If the app's data have a match twice, it still counts as one match: the same two teams
  of a sport within 12 hours, or two matches of one team in a competition with the same kick-off.

A match in this list is not a match the bookmaker has. The app looks that up only when you press **Check selections**. There are no
booking codes for the NFL, the NHL and tennis yet; their matches say so.

### Picks that can't be in a code

* **NFL, NHL and tennis:** you can still add these picks to your slip. The gold bar leaves them out ("3 of 5 picks"), the Builder names
  them, and here each of them is marked. Remove them before you check: with one of them, the check makes no code.
* **Under 50%:** the app's own line. That is why most Risky Picks have no Add button.
* **Games in play, and NBA totals and handicaps:** the Accumulator Builder has no such picks, so a code can't have them either.

### Codes with more than 20 picks

A code can hold up to 50 picks, the most that the provider takes. None with more than 20 has been tried here yet, and the provider's
documentation names no number for SportyBet Ghana. So count the picks in the bookmaker's app before you bet. The page says that too, until it
has made such a code for that bookmaker.

* **Lookups:** 50 new matches take about 100 for the check and 50 more for the code. That is more than half of the 250 that Starter has for
  a day. If you have tapped **Show what is left** on this visit, a warning says before the check that the day's lookups will not reach for the
  code as well.
* **A moved price:** the app asks for a code only if every price is still the one you confirmed. With many picks it is likelier that one of
  them moves in between. Then no code is made and no credit is spent, but all odds have to be checked again. So check shortly before you
  want the code, and compare without a long break: a check is good for 10 minutes.
* **"The check is not finished":** some matches are left because the check could not send any more requests. Nothing is wrong with these
  picks. Wait a minute, because the provider counts the requests of each minute, then tap **Check selections** again: the app goes on with
  them and remembers the others. It also remembers what it has found if a check breaks off because the provider is busy or doesn't answer,
  and says how many matches that are.

### Your picks, and those of the Accumulator Builder

What you have chosen is listed under **Picks for the code**, each pick with its own **Remove** button. It stays chosen, whatever you
search, filter or do in the Builder, until you remove it on this page or choose another pick of the same match here.

* **New picks in the Builder come in by themselves**, behind those that are here already. They replace nothing, and a pick that is
  in both is here once. If a code has no room for all of them, the page says how many wait. They come in when there is room.
* **What you remove here** stays away, also while the Builder still has it. Nothing you do here changes the Builder.
* **Picks you add here** last until you sign out, reload the page or lose the connection for longer. Then the page starts again with
  the picks of the Builder, which your device remembers.

The app reads its predictions again about every ten minutes. If something is the matter with one of your picks, it stays where it
is and gets a mark, and **Check selections** waits until you have decided about it:

* **Not available:** the match has started, or the app's list doesn't have the pick right now. The mark goes away by itself if the
  pick comes back; otherwise remove it.
* **Under 50%:** the app now gives the pick a chance under 50%, and a code takes only picks of 50% or more. Remove it, or choose
  another pick of the match. This mark, too, goes away by itself if the chance rises again.
* **Changed:** the pick has another kick-off, line, side or team now. The row shows it as it is now, and what it was when you chose
  it. **Keep** takes the pick as it is now.
* **Too early** (SportyBet Ghana only): the match starts more than 7 days from now, and SportyBet's list may not have it yet. **Remove** costs
  no lookup. **Keep** asks for it anyway, and is good until you remove the pick. If there are several, you can remove or keep all of them
  with one tap. In the Builder, **Only the next 7 days** under the "Fill my slip" buttons leaves such matches out of the list.
* **Not in your Builder:** the pick came from the Builder, and is no longer there: you removed it, or the Builder did because the
  match was off the list for a while. **Keep** makes it a pick of this page. If there are several, you can keep or remove all of
  them with one tap.
* **Same match:** two of your picks are from one match, for example one you chose here and one that came from the Builder. Remove
  one of them.

### If a check says no

Then no code was asked for. The page says one of two things:

* **"No code can be made yet"** names every pick that did not pass, and why. The app takes a match of the bookmaker only if it has both
  teams of your pick and the same kick-off (30 minutes either way), if its competition is no other one, and if the provider is sure
  of it too. It never takes a near miss, one of two that look alike, or the match of another pick. Remove the pick, or check again
  later. The small print under a refused pick says how many matches the provider listed for it and how many of them have both teams. If
  there are several, it says what tells them apart.
  **"Too many matches for these teams"** is about the length of that list: beside your match the provider lists others with similar names,
  for example of more clubs called City. The app reads a list to its end before it takes a match from it, up to 200 matches. If it can't
  see all of it, it refuses the pick, because the right match could be missing or be there twice.
* **A message about a step**, for example "Event search failed", means that the provider refused the request, could not be reached,
  or did not answer as documented. **What to do** below it says whether waiting helps, or whether you have to settle something on your
  Manage Bet Codes dashboard or in Secrets.

The small print under it, **Details for support**, has the step, the HTTP status, the provider's error code, whether the answer was
valid JSON, the names of missing fields and the provider's number of the request. If the app can't read a time, it shows how that is
written, with 0 for every figure and x for a letter: "a text like 0000-00-00T00:00:00, in UTC +70 minutes from now". If you need help,
send a screenshot of it. It never holds the key, a password or the provider's own text.

An answer that is absurdly long (over 2 MB) or nested more than 50 levels deep is not read at all. A check then fails with a message, and
a paid request counts as one whose answer got lost: see "If the answer gets lost" below.

### If the provider sends your API key back

The app looks for your API key in every answer of the provider before it shows or saves anything of it. Capitals and signs in between
make no difference. A piece of six signs or more is found too, also in the usual encodings, and so are four signs of it in a key that is
only hinted at, such as `mbc_live_ab12`, `ab12...wxyz` or `****wxyz`. Such a text is left out, and so are the provider's numbers in that
answer. The app tells you about it:

* **At a check:** the small print says **Left out: text that looks like the API key**, also if the check passed. If the text was in the
  answer for one of your picks, that pick is refused, because the text could have said that it is another match. Remove the pick, or
  check again later. If an answer holds the whole key, nothing of it is used.
* **At a booking:** it gets a warning that is saved with it, also if the text was in the check before or comes with a look-up later. You
  find it under **Your codes** whenever you open the page, also after a restart, a look-up or the end of a block, and also if the request
  failed or its outcome is unknown. A code that came with a part of the key counts. If the app could not compare all of the answer, the
  warning asks you to compare every pick. A code that came with the whole key is not used: the outcome is unknown then.
* **When you look at your credits and lookups:** the small print there says the same, and a dash stands in place of the text.
* **At an older booking:** "This record holds text that looks like your API key" means that an earlier version of the app saved such a
  text. Nothing is wrong with the booking. The app does not show the text and changes nothing in the file, so it is still in
  `booking-ledger.json` in your private repository. If somebody else can open that repository, make a new key on your Manage Bet Codes
  dashboard and put it in `MBC_API_KEY` in Secrets.

What the app can't recognise is a piece of five signs or fewer (in a number: four; beside the beginning of a key, dots or stars: three),
and a disguise that somebody invented. Of an answer that is too long to be read it looks through the first 2 MB.

### Known small limits

None of these can make a wrong code or spend anything by itself: before you pay, you compare every match, market and price.

* **Search:** a word is also found inside other names. "Serie A" also lists Serie B, "La Liga" also lists other leagues, and "auburn
  tigers to win" also lists the LSU Tigers. For one competition, use the filter **All competitions**. "over 2.5" is found, but not
  "over2.5", "over 2.5 goals" or "unders".
* **A pick that changed before you opened this page** for the first time gets no mark: the page can't know what it was in the
  Builder.
* **50 picks and one is not available:** no match can be added until you have removed that one.
* **SportyBet Ghana, more than a week ahead:** the app has picks for a month, but the provider's list for SportyBet may reach only 7 days
  ahead. That is only known from the provider's documentation, so the page marks a later match and lets you decide. If you keep it and the
  list doesn't have it, it is refused, and the page says so. Check it again closer to the day, or use the filter **Next 7 days**.
* **The count of lookups is the app's own.** It can be too low or too high. It doesn't know what the provider's website or its Telegram bot
  have used on your account. After a restart or an update of the app it knows only the codes of that day, from the booking record, at 3
  lookups a pick: checks without a code from before are missing. A request without an answer counts as used, because nobody knows.
* **A remembered match** can be out of date for up to 3 hours, for example if the bookmaker gives it another number. The odds step notices
  that and refuses the pick. Check again then: the app looks the match up anew.
* **SportyBet Ghana, competitions without a country:** its list says "Premier League" for England as well as for Ghana. The app then goes by
  the two teams and the kick-off, and refuses the pick if two matches fit. Among the 44 competitions it knows, no two clubs of one could pass
  for two of another with such a name. It can't rule that out for a league it doesn't know, so compare both names before you make a code.
* **Many picks with long lists:** a check sends 10 requests at most, because the provider's smallest plan allows no more in a minute.
  That is enough for 16 picks with 100 matches in each list. With more than 20 new matches it may send 18, for which Starter is the
  smallest plan. If that is not enough, the next check goes on with the picks that are left. Only if it has found none at all, they are
  refused: check fewer of them at once.
* **A match that the app's data have twice** is listed once, with the picks of its first entry. If it has other names in the second
  one that the app can't connect, it counts as two matches; the check at the bookmaker then names the two picks, and makes no code.
  And if you get a code with a pick of the first entry and later with the same pick of the second, the app doesn't notice that you
  have that code already. In 731 matches looked through in December 2026, none was there twice.

## Sign in, sign out, change the password

**Sign in.** Enter the owner's password on the page. The field is empty again as soon as you press **Sign in**, whether the
password was right or not. Signing in only opens the page: it asks for no code, costs nothing and sends nothing to the provider.
You stay signed in while you move around the app in the same tab. When you reload or close it, when the phone drops the connection
for longer, or when the app restarts or is updated, the page asks for the password again. The app saves no sign-in on your phone or
computer.

**Sign out.** Press **Sign out** at the top of the page. It closes the page in this tab and forgets the picks, the check and the
ticks of this visit. Your Builder picks and the booking record stay. Other tabs and devices stay signed in.

**Change the password.** Make a new line with the script, as in part 1, put it in Secrets in place of the old one, and press
**Save**. Once the change has reached the app, usually within a minute, the old password stops working and everybody is signed out,
on every device. Do this whenever somebody else may have seen the password or its hash. If you forget the password, do the same:
nobody can read it back, and nobody needs to. The booking record is not touched by it.

## What this password can and can't do

It is a simple solution for one owner, meant to be replaced once accounts with a second factor are worth the effort.

* **One password, no second factor.** Whoever knows it is the owner for this page, and the app can't tell who it was.
* **Wrong passwords.** After five wrong ones in a row everybody has to wait before the next try, in every tab and on every
  device: 1 minute, then 2, 4, 8, and 15 at most. During a wait even the right password is refused. Who is signed in already is
  not affected.
* **Where that is counted.** In the memory of the running app only, so a restart or an update starts it at zero. No list of
  tries is kept, and nobody is told about them. A long password is the real protection.
* **Somebody can keep you waiting.** Whoever can open the page can type wrong passwords and make you wait too. The app's own
  password (`NBA_EDGE_APP_PASSWORD`) keeps strangers away from the page in the first place. A reboot of the app ends a wait.
* **On its way.** The password goes to the app over an encrypted connection. As on any website, whoever runs the server could read
  it there, so use it nowhere else. The next part says how long it stays.
* **Two other doors.** Whoever can change the app's code on GitHub, or its Secrets on Streamlit, needs no password. Protect both
  accounts with a second factor.
* **An open tab stays signed in.** There is no automatic sign-out. Press **Sign out** on a computer that others use.

## What happens to the password you type

* **In your browser** it stands in the field until you press **Sign in**, shown as dots unless you tap the eye beside it. Then the
  page empties the field. The password is in no address, and the page keeps no copy of it in the browser. If your phone offers to
  remember it, that is your choice.
* **In your session on the server.** Streamlit, which the app runs on, puts the text of every field in the data of your session
  (`st.session_state` is the part of it that a page can read), and so also the password. The app can't prevent that. It takes the
  password out of there before it does anything else, and checks it only then. That goes for wrong passwords too. If you tap
  something else while the page is still loading, or the connection drops just then, your browser sends the password once more,
  even after a restart of the app. The app deletes that copy before it does anything else.
* **What the app can't take away.** Streamlit holds the message that brought the password while it builds the page, and its web
  server holds your last message until the next one comes: so until your next tap, or until you close the page. Python clears away
  what is left of it from time to time, not at once, and it can't wipe it: bits can stay in the server's memory until something
  else is written there, or until the app restarts. No page shows any of this.
* **Nowhere else.** The app writes the password in no log, file, database or message, not in the booking record either, and
  sends it to nobody.

The app's own password box works in the same way: see part 5 of `docs/CLOUD_DEPLOYMENT.md`.

## What it costs

Read on the provider's website on 2026-12-26. Prices can change: look at `https://managebetcodes.app` before you pay.

| Plan | Price | Codes (2 credits each) | Data lookups |
|---|---|---|---|
| Free | ₦0 | 5 credits once, so 2 codes | 300 in 14 days, 100 a day at most |
| Starter | ₦999 a month, or ₦399 a week | 28 credits a day, so 14 codes a day | free: 2,000 a month, 250 a day at most |
| Pro | ₦2,499 a month, or ₦999 a week | 93 credits a day, so 46 codes a day | free: 4,000 a month, 400 a day at most |
| Tipster | ₦4,999 a month, or ₦1,999 a week | 190 credits a day, so 95 codes a day | free: 8,000 a month, 750 a day at most |
| Developer | ₦4,999 a month | 1,000 credits a month, so 500 codes | 1 credit per 50 |
| Scale | ₦9,999 a month | 3,000 credits a month, so 1,500 codes | 1 credit per 50 |

The free credits are given only once. **Starter** is the smallest plan with which this page can go on after them. The credits of a day are
new at midnight, Ghana time, and what is left over is gone. The provider's website and its Telegram bot use the same ones. This page has
been used with the free plan and with Starter so far. If it refuses to work with another one, look at **What to do** and **Details for
support**.

A code for SportyBet Ghana costs the same as one for 1xBet Ghana. Made here it costs 2 credits. A 1xBet code that the provider converts for
SportyBet costs 4, 2 for each step, and a pick can get lost on the way.

A check uses 2 lookups per pick: one for the provider's list of matches and one for the odds. It uses another one when a team has to be
looked for under a second name, and one for every further 50 matches of a long list, three at most. Generating uses 1 more per pick,
because the odds are checked again first. A slip of 5 picks therefore takes about 15 lookups from check to code, and one of 50 picks
about 150.

### How the app saves and counts lookups

* **A match that was found is remembered for 3 hours**, for all visits, so that the next check asks only for its odds. That holds for the
  same bookmaker and as long as the match has the same teams, competition and kick-off in the app, and has not started. The odds are asked
  for every time, and again right before you pay, with every check as before. If the odds step refuses the pick, the app forgets the match.
* **Picks that are too early** for SportyBet's list are marked before anything is asked. Removing them costs nothing.
* **What that saves**, counted in the tests with made-up matches:

  | From check to code | Before | Now |
  |---|---|---|
  | 5 picks checked a second time, for example because the 10 minutes were over | 10 for the check | 5 |
  | 10 picks, of which 3 are too early | 34 | 21 |
  | 10 picks, of which the odds step refuses 1 | 47 | 38 |

  5 picks that are checked once and booked still take 15.
* **The count** adds one for each match that is searched for, one for each further page of a long list and one for each pick whose odds are
  asked for. A request that the provider has refused doesn't count. A day begins at midnight, Ghana time. The line under **Check selections**
  says how many the next check will use, and how many were used today.
* **Before a check that goes over your daily limit** there is a warning, if you have tapped **Show what is left** on this visit: only then the
  app knows the limit. The button still works. If the provider has said that today's lookups are used up, the page says so until midnight.
* **Where it is kept:** only in the memory of the running app, never in a file, the log or the booking record. A restart or an update of the
  app starts it anew.

## What the provider's documentation says, and what it does not

Said there: SportyBet Ghana is listed as `sportybet_gh` and 1xBet Ghana as `onexbet_gh`, both with search, resolve and booking switched
on. Strict mode means that every pick must resolve or no code is made. With `accept_odds_change: false` a moved price is refused, but only
"beyond the tolerance", and that tolerance is not given. The provider loads each code back before it calls it verified. Of SportyBet it
says: "This is Manage Bet Codes' own API. It is not SportyBet's official or internal API."

Not said there: that the codes load in the bookmaker's **Ghana** app. The guide for 1xBet warns that codes from sister sites often fail to
load because promotions or regional markets differ. A first code that was made here for 1xBet Ghana loaded in its Ghana app on 2026-12-26,
and a first one for SportyBet Ghana loaded in its Ghana app on 2026-12-27. Still compare every pick and price before you use a code.

The app therefore checks the odds itself right before it asks for the code, and refuses any difference at all.

**The other football markets** (scores, halves, corners, shots and so on, read on 2026-12-30). The provider's public list of markets needs no key
and costs nothing. It has 954 entries now. A pick is only sent if an entry has the same meaning, the same part of the match and the same
line (`nba_edge/code_markets.py`). That is so for 361 picks of a match, in 51 of the 106 newer markets. These are refused, each with its reason:

* **Handicaps:** the list doesn't say whose handicap the line is, or how one is written. The app could end up on the wrong side.
* **Cards of a team or a half:** there are two card counts in the list, "cards" and "booking points". It doesn't say which one counts a
  yellow card as 1 and a red card as 2, as SportyBet Ghana's rules do.
* **Players:** the documentation names a field for the player, but not what an answer looks like. So the app could not check that the code has
  the right one.
* **Double chance with goals, goals in a row, an exact number of corners:** the list has such markets, but its names for the picks are not clear.
* **The rest,** such as goal times, second half corners and yellow cards, is not in the list at all.

The app's own line holds for them too: a code takes only picks of 50% or more. Correct scores, winning margins, exact goals and nearly all half
time/full time picks are below it, so they can't go into a code although the provider lists them.

One look at the markets of a real match, which costs a lookup, would answer the first four. Two lines are not shown in the documentation
either: First Goal is asked for as goal 1, and Race to 5 Corners with the line 5. If the provider writes these in another way, the check refuses
the pick and says so. No answer for any of these markets has been seen yet. Which of them SportyBet Ghana has for a match only shows in the
check. Corners, shots, cards and goal times go to SportyBet only, because the rules of 1xBet were not compared.

Two things there are easy to get wrong (read on 2026-12-25). Draw or Away is called `2X`: in the provider's list of 906 markets no
selection is called `X2`. And its example of a search asks for two matches and shows an answer with one result. So the app takes
neither the number nor the order of the results to mean anything. It looks at the teams, the competition and the kick-off of each
one, and names every pick that got none.

Two things are different with SportyBet there. The matches in its list have the name of the competition without the country, and its list of
competitions says `"window_days": 7`. See "Known small limits" for what follows from that. The app asks for a match in SportyBet's own
spelling of the teams first, for example "Man Utd", and in the other one only if that finds nothing. For 1xBet it is the other way round.

Of what is left on your account (read on 2026-12-27) it describes the credits: how many are used, allowed and left, and whether they are
given once or daily. Of the lookups (`data_metering`) and of the credits of an API plan (`api_credits`) it only says that they are in the
answer. How it tells the lookups was seen in the first real answers, on 2026-12-27. The page shows the names with spaces:

* **With the free plan** "trial units used" and "trial units limit" are what counts. After a check of 3 picks and the request for a code the
  first one was 9 higher. That is 3 per pick, as documented. "search units used" stayed 0.
* **With Starter** "search daily limit" and "search monthly limit" are what the plan allows: 250 and 2,000, as documented. The provider's own
  account page shows no more than these two for such a plan either. "search units used" was 0 before the first check. If it ever counts
  something, the page shows it under this name, because the documentation doesn't say since when it counts.
* **Today's lookups** have no name with either of them. "today credits" are the credits that were spent today.

No key was available when this was built, so the app follows the documented field names and refuses an answer that looks different. The
message then names the step and what is different: no code was requested, and the app needs a small change. The first checks with a real
key were on 2026-12-26. The key was accepted, and the search answered as documented. The app asked for 10 matches per pick then, which was
too few for three of four picks. When it asked for more, every pick passed with its odds, but the app could not read when the provider's
plan ends: "expires_at: a text". Most likely that time came without its time zone, which the documentation shows as a Z at the end. Since
the app reads such a time, a check for 1xBet Ghana has passed and a first code was made. On 2026-12-27 a check for SportyBet Ghana passed
as well, with all 3 picks. The request for its code was refused, because there were not enough credits left. With the plan Starter a first
code for SportyBet Ghana was made on the same day. Not seen yet: a further page of a list, and the look-up of a lost request.

So a time without a time zone counts as UTC, which is Ghana time, but only if it lies where it has to lie then:

* **The end of a plan:** within the next 11 minutes. The provider promises 10, and two clocks can differ a little.
* **The start of a lost request:** from 2 minutes before to 10 minutes after the app sent it.

Every other time zone is a quarter of an hour off at least, so such a time can't be meant in another way. If it lies elsewhere, the app
refuses it as before. A kick-off always needs its time zone, because an hour off can be another match.

## If the answer gets lost

If the provider does not answer in time, or with something the app can't read, a code may or may not exist, and you may or may not have
been charged. The app never takes that for a failure. It marks the request as **Outcome unknown** and blocks those picks, on every
device and after every restart, until one of these happens:

* **Look up what happened** (free) finds the request at the provider, by its number or by the key it was sent with. If there is a
  code, the page shows it. If the provider says it failed, you can ask again.
* You end the block yourself, under **The look-up doesn't settle it**. That is possible from 10 minutes after the request. The app
  asks the provider once more first. Look at the history on your Manage Bet Codes dashboard before you do it: if the lost request
  did make a code, asking again pays a second time.

Nothing else ends a block: no waiting, no restart, no new check. Other picks are not blocked.

If an answer came but was not as documented, the entry says what was different. It also tells you a code that such an answer names. Look
that code up before you use it: the provider has not said that it worked. If the app can't read what comes with a code, it shows the code
and tells you to compare every pick. If the outcome can't be saved in the booking record, the page shows it all the same. Copy the code
then, because it is gone when you close the page. The picks stay blocked until you look it up.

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

The file holds, for each paid request: a fingerprint of the booking, the attempt's number, the bookmaker, the picks as text, the
odds, the time, the outcome, the code, the credits, the provider's numbers and the app's warnings. It never holds a token, the
password, its hash or anything about bets, and nothing in which the app recognises your API key or a part of it. Only an earlier
version of the app could save a changed copy of the key: see "If the provider sends your API key back". You can read the file, and
so can anyone you add to the repository and anyone who has the token. It is not encrypted. Every version stays in the repository's
history. Once the file holds 300 requests, or 6,000 picks in them, settled ones older than 30 days leave it; an open one never does.

The app refuses a repository that is public, or that is the one with the app's own data. Streamlit's documentation says that
Community Cloud apps "do not guarantee the persistence of local file storage", so a file beside the app would not have worked.

What it can't prevent: a second charge after you end a block although a code existed; a charge for picks that differ by at least
one, which is another booking; and codes made outside the app. If the file is deleted, the page stops and asks you before it makes a
new one, because the old one may have held an open request.

## Where it is in the code

`nba_edge/booking/owner.py` (the owner's password), `browse.py` (finding a match), `client.py` (the seven API calls and their errors),
`answers.py` (what every answer has to pass first: its size, and that it doesn't repeat the API key), `matching.py` (whether a match of
the bookmaker is that of a pick), `workflow.py` (the rules), `memory.py` (the matches that are remembered and the count of the lookups),
`usage.py` (the credits and lookups that are left), `ledger.py` (the lasting record), `app_pages/booking_codes.py` (the page) and
`scripts/booking_password_hash.py` (makes the hash). The buttons under a code are in `nba_edge/ui/slip.py`, the text for WhatsApp in
`nba_edge/share.py`, and `app_pages/mixed_slip.py` saves the slip. The tests are `tests/test_booking_owner.py`, `test_booking_browser.py`,
`test_booking_codes.py`, `test_booking_sportybet.py`, `test_booking_matching.py`, `test_booking_search_results.py`,
`test_booking_long_lists.py`, `test_booking_long_codes.py`, `test_booking_plan_end.py`, `test_booking_paid_answers.py`, `test_booking_errors.py`,
`test_booking_key_in_answers.py`, `test_booking_key_warnings.py`, `test_booking_nested_answers.py`, `test_booking_usage.py`,
`test_booking_fewer_lookups.py`, `test_booking_next_steps.py`, `test_booking_ledger.py` and `test_booking_page.py`. Every call to the
provider and to GitHub is mocked there, and the password and the keys are made up.

`_try()` in the page takes a typed password out of the session, and `_drop_copies()` in `nba_edge/ui/password_gate.py` deletes one
that was sent twice. `test_booking_page.py` and `test_password_gate.py` check that in Streamlit's own data, where a page can't look.
How Streamlit keeps and drops the text of a field can change with its version, so run these tests before you raise the version in
`requirements.txt`.
