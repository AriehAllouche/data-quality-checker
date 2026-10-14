import pandas as pd

from interactive_cleaner import (
    CleanConfig,
    Edit,
    apply_edits,
    detect_issues,
    extract_edits_from_editor,
    validate_edits,
)


def test_detects_missing_negative_exact_and_normalized_duplicates():
    df = pd.DataFrame(
        {
            "email": [
                "alice@example.com",
                "",
                "a@example.com ",
                " a@example.com",
                "alice@example.com",
            ],
            "prix": [12.0, -5.0, 8.0, 8.0, 12.0],
        },
        index=[10, 20, 30, 40, 50],
    )
    config = CleanConfig(
        colonnes_obligatoires=["email"],
        colonnes_uniques=["email"],
        types_colonnes={"email": "email", "prix": "nombre_positif"},
    )

    issues = detect_issues(df, config)

    assert any(issue.index == 20 and issue.colonne == "email" for issue in issues["manquantes"])
    assert any(issue.index == 20 and issue.type_anomalie == "negatif" for issue in issues["aberrantes"])
    assert any(issue.index == 50 and issue.type_anomalie == "doublon_exact" for issue in issues["doublons"])
    assert any(issue.index == 40 and issue.type_anomalie == "doublon_normalise" for issue in issues["doublons"])


def test_validation_rejects_bad_date_and_placeholder_but_accepts_valid_email():
    df = pd.DataFrame(
        {"date": ["2024-01-01"] * 3, "email": ["a@example.com"] * 3},
        index=[42, 43, 44],
    )
    config = CleanConfig(
        colonnes_obligatoires=["date", "email"],
        types_colonnes={"date": "date", "email": "email"},
    )
    edits = [
        Edit(42, "date", "31/02/2024"),
        Edit(43, "email", "N/A"),
        Edit(44, "email", "contact@example.fr"),
    ]

    result = validate_edits(edits, df, config)

    assert [(edit.index, edit.colonne) for edit in result.valides] == [(44, "email")]
    assert len(result.erreurs) == 2
    assert "date valide" in result.erreurs[0]["message"]
    assert "obligatoire" in result.erreurs[1]["message"]


def test_apply_edits_preserves_source_index_and_independent_cells():
    original = pd.DataFrame(
        {"email": ["old@example.com", "bad"], "statut": ["actif", "ancien"]},
        index=[100, 200],
    )
    edits_email = extract_edits_from_editor(
        {1: {"email": "new@example.com"}},
        original.loc[[100, 200]],
    )

    first_update, log = apply_edits(original, edits_email)
    edits_statut = [Edit(200, "statut", "actif")]
    updated, log = apply_edits(first_update, edits_statut, change_log=log)

    assert original.loc[200, "email"] == "bad"
    assert updated.loc[100].to_dict() == original.loc[100].to_dict()
    assert updated.loc[200].to_dict() == {
        "email": "new@example.com",
        "statut": "actif",
    }
    assert [(entry.index, entry.colonne) for entry in log] == [
        (200, "email"),
        (200, "statut"),
    ]
    assert all(entry.type_correction == "manuelle" for entry in log)


def test_detects_mixed_date_formats_and_inconsistent_case():
    df = pd.DataFrame(
        {
            "date": [
                "2024-01-01", "2024-01-02", "2024-01-03",
                "2024-01-04", "2024-01-05", "06/01/2024",
            ],
            "nom": ["Alice", "Bob", "Chloé", "David", "Emma", "FRANÇOIS"],
        },
        index=[11, 12, 13, 14, 15, 16],
    )
    config = CleanConfig(types_colonnes={"date": "date", "nom": "texte"})

    issues = detect_issues(df, config)

    assert any(issue.index == 16 and issue.type_anomalie == "date_format_mixte"
               for issue in issues["aberrantes"])
    assert any(issue.index == 16 and issue.type_anomalie == "casse_incoherente"
               for issue in issues["aberrantes"])
