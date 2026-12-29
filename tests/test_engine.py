from src.spellchecker.engine import SpellCheckerEngine

def test_candidates_and_prior():
    engine = SpellCheckerEngine(["the", "there", "their", "giraffe"])
    assert engine.p_w("the") == 0.25
    matches = dict(engine.get_candidates("teh", max_distance=1))
    assert matches.get("the") == 1
