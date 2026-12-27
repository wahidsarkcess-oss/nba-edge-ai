"""NBA Edge AI System Operator (phase 1, read-only): a conversational way to operate the predictions the system has
already produced.

THE RULE: the existing prediction engines are the only source of predictions. The operator never analyses a fixture,
never creates, changes or re-scores a prediction, and never picks legs by any rule of its own. It

  1. reads a request with a strict, rules-based parser (``parser``; no LLM, no network, no secrets) into a validated
     set of filters (``constraints``);
  2. takes the Accumulator Builder's own selection pool (``accumulator.pool``) in the Builder's own order (strong
     football favourites to win, then the highest existing probability) and traces every leg back to its stored
     prediction record (``retrieval``);
  3. applies the user's filters, keeps one selection per match, takes the first N that qualify, and checks the
     result with the existing combination maths, leg checks and mixed-slip validation (``proposal``);
  4. explains what passed, what was excluded and which requested constraints could not be met (``presenter``).

Nothing here writes anything: no slip is saved, no prediction record is touched, no bet is placed and nothing talks
to a bookmaker. Saved accumulators and mixed slips can be read back (``saved``), never changed.
"""
