"""Private booking codes: the owner turns picks of the accumulator pool into a bookmaker's booking code, through the
Manage Bet Codes API (https://managebetcodes.app/docs).

  owner     who may use it: whoever knows the owner's password, checked on the server against an Argon2id hash
  client    the few API calls the feature needs, with the key kept on the server
  ledger    the lasting private record of paid requests, so that none is charged twice, also after a restart
  workflow  picks -> fixtures -> review -> explicit confirmation -> one request for a code
  memory    what the running app remembers to use fewer data lookups: matches that were found, and how many were used today
  usage     how many credits and data lookups are left, when the owner asks

A booking code only fills a betslip. Nothing here predicts, signs in to a bookmaker, stakes money or places a bet.
"""
