from nba_edge.teams import full_name, matchup


def test_full_names_and_fallback():
    assert full_name("GSW") == "Golden State Warriors" and full_name("LAC") == "Los Angeles Clippers"
    assert matchup("GSW", "MEM") == "Golden State Warriors @ Memphis Grizzlies"
    assert matchup("BOS", "NYK", " at ") == "Boston Celtics at New York Knicks"
    assert full_name("XYZ") == "XYZ"   # unknown codes are shown as they are
