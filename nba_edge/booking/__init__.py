"""Private booking codes: the owner turns picks of the accumulator pool into a bookmaker's booking code, through the
Manage Bet Codes API (https://managebetcodes.app/docs).

  owner     who may use it: one Google account, checked on the server (Streamlit's OIDC sign-in)
  client    the few API calls the feature needs, with the key kept on the server
  ledger    the lasting private record of paid requests, so that none is charged twice, also after a restart
  workflow  picks -> fixtures -> review -> explicit confirmation -> one request for a code

A booking code only fills a betslip. Nothing here predicts, signs in to a bookmaker, stakes money or places a bet.
"""
