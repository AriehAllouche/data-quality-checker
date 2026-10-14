import pandas as pd

from data_quality import (
    analyser_coherence,
    analyser_completude,
    analyser_unicite,
    calculer_scores,
    calculer_scores_dataframe,
)
from interactive_cleaner import Edit, apply_edits


def score_historique(df: pd.DataFrame) -> dict:
    return calculer_scores(
        df,
        analyser_completude(df),
        analyser_unicite(df),
        analyser_coherence(df),
    )


def test_dataframe_score_matches_legacy_score_for_reference_data():
    df = pd.DataFrame(
        {
            "email": ["alice@example.com", None, "bob@example.com"],
            "prix": [10, -3, 15],
        }
    )

    expected = {
        "Score de complétude": 83.3,
        "Score d'unicité": 100.0,
        "Score de cohérence": 90.0,
        "Score de qualité global": 90.3,
    }
    assert score_historique(df) == expected
    assert calculer_scores_dataframe(df) == expected


def test_score_improves_after_valid_cleaning_edits():
    df = pd.DataFrame(
        {
            "email": ["alice@example.com", None, "bob@example.com"],
            "prix": [10, -3, 15],
        }
    )
    cleaned, _ = apply_edits(
        df,
        [Edit(1, "email", "carol@example.com"), Edit(1, "prix", 3)],
    )

    assert calculer_scores_dataframe(cleaned)["Score de qualité global"] > (
        calculer_scores_dataframe(df)["Score de qualité global"]
    )
