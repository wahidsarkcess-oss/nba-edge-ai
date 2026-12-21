"""Chart and status colours for the "Graphite & Gold" look, shared by every page so charts read as one system.

Series colours follow ``chartCategoricalColors`` in .streamlit/config.toml (checked for colour-blind separation
on the dark surface). Status colours are kept for states only and never reused as series colours. Visual only:
nothing here touches data or predictions."""

GOLD = "#D4AF37"        # primary accent: the model, the headline series
GOLD_HI = "#E6C364"
TEAL = "#2DD4BF"        # positive: wins, gains, healthy
RED = "#F06262"         # negative: losses, errors
AMBER = "#E8913A"       # warning, attention
BLUE = "#5B9CF0"        # pending, informational
MUTED = "#9AA0AA"       # secondary text, neutral states
RULE = "#6B717C"        # reference lines (50%, perfect calibration, break-even)
SURFACE = "#0E0F12"     # page background: used for the 2px gap between adjacent bars

# categorical series, in fixed order (never cycled): gold, teal, blue, orange, violet, magenta, green
SERIES = ["#B88F28", "#1FA391", "#4C8DEB", "#E76624", "#9887EF", "#E24D8B", "#0AAC23"]
MODEL, BOOK = SERIES[0], SERIES[2]          # model versus bookmaker comparisons
POSITIVE, NEGATIVE = "#1FA391", "#C24A4A"   # the two poles of a diverging (above/below zero) encoding
