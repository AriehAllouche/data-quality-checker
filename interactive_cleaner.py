# -*- coding: utf-8 -*-
"""
Module de nettoyage interactif des données (Human-in-the-Loop).

Toutes les fonctions de ce module sont pures : elles ne dépendent
ni de Streamlit ni d'un chemin de fichier. Elles prennent un
DataFrame et une configuration en entrée et renvoient des résultats
exploitables par l'interface.

Le module expose :
  - CleanConfig : dataclass décrivant les règles de validation.
  - auto_detect_config : pré-remplit la config depuis les détections existantes.
  - detect_issues : détecte les anomalies par catégorie.
  - validate_edits : valide des corrections manuelles.
  - apply_edits : applique les corrections validées et journalise.
  - Correction automatiques sûres (strip, casse, dates, doublons).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from math import isfinite
from typing import Any, Literal

import numpy as np
import pandas as pd


# ============================================================
#  TYPES & CONSTANTES
# ============================================================

ColumnType = Literal[
    "texte", "nombre", "nombre_positif", "email", "telephone", "date", "code_postal"
]

PLACEHOLDERS: set[str] = {
    "n/a", "na", "null", "none", "x", "xx", "-", "?", "tbd", "inconnu", "inconnue",
    "nd", "n.d", "n.d.", "/", ".", "vide", "empty",
}

EMAIL_RE = re.compile(r"^[\w\.-]+@[\w\.-]+\.[a-zA-Z]{2,}$")
TEL_RE = re.compile(r"^(?:\+33|0033|0)[1-9](?:[\s.-]?\d{2}){4}$")
CP_RE = re.compile(r"^\d{5}$")
DATE_PATTERNS: list[tuple[str, str]] = [
    ("%Y-%m-%d", r"^\d{4}-\d{2}-\d{2}$"),
    ("%d/%m/%Y", r"^\d{2}/\d{2}/\d{4}$"),
    ("%d-%m-%Y", r"^\d{2}-\d{2}-\d{4}$"),
    ("%Y/%m/%d", r"^\d{4}/\d{2}/\d{2}$"),
]


def _is_text_series(serie: pd.Series) -> bool:
    """Compatibilité avec les colonnes texte object et StringDtype de pandas."""
    return pd.api.types.is_string_dtype(serie.dtype)


@dataclass
class CleanConfig:
    """Configuration des règles de validation pour le nettoyage."""
    colonnes_obligatoires: list[str] = field(default_factory=list)
    colonnes_uniques: list[str] = field(default_factory=list)
    types_colonnes: dict[str, ColumnType] = field(default_factory=dict)


# ============================================================
#  DÉTECTION AUTOMATIQUE DE CONFIGURATION
# ============================================================

def auto_detect_config(df: pd.DataFrame) -> CleanConfig:
    """Pré-remplit la config à partir des heuristiques déjà présentes dans l'outil."""
    obligatoires: list[str] = []
    uniques: list[str] = []
    types: dict[str, ColumnType] = {}

    for col in df.columns:
        nom = col.lower()
        s = df[col]

        # Colonnes obligatoires : nom suggère un identifiant ou contact clé
        if any(k in nom for k in ["id", "code", "email", "mail", "nom", "name", "prenom"]):
            obligatoires.append(col)

        # Colonnes uniques : nom suggère un identifiant
        if any(k in nom for k in ["id", "code", "email", "mail", "uuid", "ref"]):
            uniques.append(col)

        # Type attendu
        if pd.api.types.is_numeric_dtype(s):
            nom_lower = nom
            if any(k in nom_lower for k in ["prix", "price", "montant", "amount", "age", "quantite", "quantity", "stock", "ca", "chiffre", "salaire", "tarif"]):
                types[col] = "nombre_positif"
            else:
                types[col] = "nombre"
        elif pd.api.types.is_datetime64_any_dtype(s):
            types[col] = "date"
        elif _detect_format_for_config(df[col]) == "Email":
            types[col] = "email"
        elif _detect_format_for_config(df[col]) == "Telephone":
            types[col] = "telephone"
        elif _detect_format_for_config(df[col]) == "Code postal":
            types[col] = "code_postal"
        elif _detect_format_for_config(df[col]) == "Date":
            types[col] = "date"
        else:
            types[col] = "texte"

    return CleanConfig(
        colonnes_obligatoires=obligatoires,
        colonnes_uniques=uniques,
        types_colonnes=types,
    )


def _detect_format_for_config(s: pd.Series) -> str:
    """Détecte le format dominant d'une colonne pour la config."""
    s_clean = s.dropna()
    if len(s_clean) == 0:
        return "Texte"
    if pd.api.types.is_numeric_dtype(s):
        return "Numerique"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "Date"
    echantillon = s_clean.astype(str).str.strip().head(50)
    total = len(echantillon)
    if total == 0:
        return "Texte"

    nb_emails = sum(1 for v in echantillon if EMAIL_RE.match(v))
    nb_tels = sum(1 for v in echantillon if TEL_RE.match(v))
    nb_cps = sum(1 for v in echantillon if CP_RE.match(v))
    nb_dates = sum(
        1 for v in echantillon
        if any(re.search(pattern, v) for _, pattern in DATE_PATTERNS)
    )

    seuil = max(1, total // 3)
    if nb_emails >= seuil:
        return "Email"
    if nb_tels >= seuil:
        return "Telephone"
    if nb_cps >= seuil:
        return "Code postal"
    if nb_dates >= seuil:
        return "Date"
    return "Texte"


# ============================================================
#  VALIDATION DE VALEURS
# ============================================================

def _is_missing_or_placeholder(val: Any, col: str, config: CleanConfig) -> bool:
    """True si la valeur est vide ou placeholder (sur colonne obligatoire)."""
    if pd.isna(val):
        return True
    s = str(val).strip()
    if s == "":
        return True
    if col in config.colonnes_obligatoires and s.lower() in PLACEHOLDERS:
        return True
    return False


def _validate_value(val: Any, col: str, config: CleanConfig) -> str | None:
    """Valide une valeur selon le type attendu. Retourne un message d'erreur ou None."""
    type_attendu = config.types_colonnes.get(col, "texte")

    # Vide / placeholder sur colonne obligatoire
    if _is_missing_or_placeholder(val, col, config):
        if col in config.colonnes_obligatoires:
            return f"Valeur vide ou non significative (« {str(val).strip()} ») refusée pour la colonne obligatoire « {col} »."
        return None  # Vide accepté sur colonne non obligatoire

    s = str(val).strip()

    if type_attendu == "email":
        if not EMAIL_RE.match(s):
            return f"« {s} » n'est pas un email valide pour la colonne « {col} »."
    elif type_attendu == "telephone":
        telephone_compact = re.sub(r"[\s().-]", "", s)
        telephone_international = re.fullmatch(r"\+?[1-9]\d{7,14}", telephone_compact)
        if not TEL_RE.match(s) and not telephone_international:
            return f"« {s} » n'est pas un numéro de téléphone valide pour la colonne « {col} »."
    elif type_attendu == "code_postal":
        if not CP_RE.match(s):
            return f"« {s} » n'est pas un code postal valide (5 chiffres) pour la colonne « {col} »."
    elif type_attendu == "date":
        if not _parse_date(s):
            return f"« {s} » n'est pas une date valide pour la colonne « {col} »."
    elif type_attendu in ("nombre", "nombre_positif"):
        try:
            num = float(s.replace(",", "."))
        except (ValueError, TypeError):
            return f"« {s} » n'est pas un nombre valide pour la colonne « {col} »."
        if not isfinite(num):
            return f"« {s} » n'est pas un nombre fini valide pour la colonne « {col} »."
        if type_attendu == "nombre_positif" and num < 0:
            return f"« {s} » est négatif alors que la colonne « {col} » doit contenir une valeur positive."

    return None


def _parse_date(s: str) -> datetime | None:
    """Tente de parser une date avec les formats connus."""
    for fmt, pat in DATE_PATTERNS:
        if re.match(pat, s.strip()):
            try:
                return datetime.strptime(s.strip(), fmt)
            except ValueError:
                pass
    # Essai large : pandas
    try:
        return pd.to_datetime(s, errors="raise").to_pydatetime()
    except Exception:
        return None


# ============================================================
#  DÉTECTION D'ANOMALIES
# ============================================================

@dataclass
class IssueRow:
    """Une anomalie détectée."""
    index: int        # index d'origine du DataFrame
    colonne: str
    valeur_actuelle: Any
    type_anomalie: str   # "manquante", "negatif", "email_invalide", etc.
    message: str


def detect_issues(
    df: pd.DataFrame, config: CleanConfig
) -> dict[str, list[IssueRow]]:
    """Détecte les anomalies par catégorie, indexées par l'index d'origine.

    Retourne un dict avec trois clés :
      - "manquantes" : cellules vides sur colonnes obligatoires
      - "aberrantes" : valeurs négatives anormales, formats invalides (email, tel, date, cp), espaces, casse
      - "doublons"   : doublons exacts et doublons après normalisation
    """
    manquantes: list[IssueRow] = []
    aberrantes: list[IssueRow] = []
    date_patterns = [(fmt, re.compile(pattern)) for fmt, pattern in DATE_PATTERNS]

    def append_issues(
        mask: pd.Series,
        col: Any,
        issue_type: str,
        message_builder,
        destination: list[IssueRow] = aberrantes,
    ) -> None:
        """Crée des objets uniquement pour les cellules déjà repérées par masques."""
        selected = mask.fillna(False)
        for idx in df.index[selected.to_numpy(dtype=bool)]:
            value = df.at[idx, col]
            destination.append(IssueRow(
                index=idx,
                colonne=col,
                valeur_actuelle=value,
                type_anomalie=issue_type,
                message=message_builder(idx, value),
            ))

    for col in df.columns:
        type_attendu = config.types_colonnes.get(col, "texte")
        s = df[col]
        texte = s.astype("string")
        nettoye = texte.str.strip()
        cellule_vide = s.isna() | nettoye.eq("").fillna(False)
        obligatoire_vide = cellule_vide
        if col in config.colonnes_obligatoires:
            obligatoire_vide = obligatoire_vide | nettoye.str.lower().isin(
                PLACEHOLDERS
            ).fillna(False)
            append_issues(
                obligatoire_vide,
                col,
                "manquante",
                lambda idx, _value: (
                    f"Ligne {idx}, colonne « {col} » : valeur manquante ou placeholder."
                ),
                destination=manquantes,
            )
        a_verifier = ~obligatoire_vide

        if type_attendu in ("nombre", "nombre_positif"):
            numerique = pd.to_numeric(
                nettoye.str.replace(",", ".", regex=False), errors="coerce"
            )
            valeur_finie = pd.Series(
                np.isfinite(numerique.fillna(0).to_numpy(dtype=float)),
                index=df.index,
            )
            nombre_invalide = a_verifier & (numerique.isna() | ~valeur_finie)
            append_issues(
                nombre_invalide,
                col,
                "nombre_invalide",
                lambda idx, value: (
                    f"Ligne {idx}, colonne « {col} » : valeur non numérique "
                    f"(« {str(value).strip()} »)."
                ),
            )
            if type_attendu == "nombre_positif":
                negatif = a_verifier & numerique.lt(0).fillna(False)
                append_issues(
                    negatif,
                    col,
                    "negatif",
                    lambda idx, value: (
                        f"Ligne {idx}, colonne « {col} » : valeur négative ({value})."
                    ),
                )

        if type_attendu == "email":
            invalid_email = a_verifier & ~nettoye.str.fullmatch(
                EMAIL_RE.pattern, na=False
            )
            append_issues(
                invalid_email,
                col,
                "email_invalide",
                lambda idx, value: (
                    f"Ligne {idx}, colonne « {col} » : email invalide "
                    f"(« {str(value).strip()} »)."
                ),
            )
        elif type_attendu == "telephone":
            compact = nettoye.str.replace(r"[\s().-]", "", regex=True)
            telephone_valide = (
                nettoye.str.fullmatch(TEL_RE.pattern, na=False)
                | compact.str.fullmatch(r"\+?[1-9]\d{7,14}", na=False)
            )
            append_issues(
                a_verifier & ~telephone_valide,
                col,
                "tel_invalide",
                lambda idx, value: (
                    f"Ligne {idx}, colonne « {col} » : téléphone invalide "
                    f"(« {str(value).strip()} »)."
                ),
            )
        elif type_attendu == "code_postal":
            append_issues(
                a_verifier & ~nettoye.str.fullmatch(CP_RE.pattern, na=False),
                col,
                "cp_invalide",
                lambda idx, value: (
                    f"Ligne {idx}, colonne « {col} » : code postal invalide "
                    f"(« {str(value).strip()} »)."
                ),
            )
        elif type_attendu == "date":
            date_valide = pd.Series(False, index=df.index)
            formats = pd.Series(pd.NA, index=df.index, dtype="object")
            for format_cible, pattern in date_patterns:
                correspond = nettoye.str.match(pattern, na=False)
                formats.loc[correspond] = format_cible
                parsed = pd.to_datetime(
                    nettoye.where(correspond), format=format_cible, errors="coerce"
                )
                date_valide |= parsed.notna()
            restantes = a_verifier & ~date_valide
            if restantes.any():
                date_valide |= pd.to_datetime(
                    nettoye.where(restantes), errors="coerce", format="mixed"
                ).notna()
            append_issues(
                a_verifier & ~date_valide,
                col,
                "date_invalide",
                lambda idx, value: (
                    f"Ligne {idx}, colonne « {col} » : date invalide "
                    f"(« {str(value).strip()} »)."
                ),
            )
            formats_connus = formats.dropna().value_counts()
            if len(formats_connus) >= 2:
                dominant = formats_connus.idxmax()
                formats_mixtes = formats.notna() & formats.ne(dominant)
                append_issues(
                    a_verifier & date_valide & formats_mixtes,
                    col,
                    "date_format_mixte",
                    lambda idx, _value: (
                        f"Ligne {idx}, colonne « {col} » : format de date "
                        "différent des autres valeurs."
                    ),
                )

        if _is_text_series(s):
            espaces = s.notna() & texte.ne(nettoye).fillna(False)
            append_issues(
                espaces,
                col,
                "espaces",
                lambda idx, _value: (
                    f"Ligne {idx}, colonne « {col} » : espaces superflus détectés."
                ),
            )
            if texte.notna().sum() > 5:
                styles = np.select(
                    [
                        texte.str.islower().fillna(False).to_numpy(),
                        texte.str.isupper().fillna(False).to_numpy(),
                        texte.str.istitle().fillna(False).to_numpy(),
                    ],
                    ["minuscules", "majuscules", "nom_propre"],
                    default="autre",
                )
                styles_series = pd.Series(styles, index=df.index)
                frequences = styles_series[styles_series != "autre"].value_counts()
                if len(frequences) >= 2:
                    dominant = frequences.idxmax()
                    casse_incoherente = s.notna() & styles_series.ne(dominant)
                    append_issues(
                        casse_incoherente,
                        col,
                        "casse_incoherente",
                        lambda idx, _value: (
                            f"Ligne {idx}, colonne « {col} » : casse différente "
                            "de la forme dominante."
                        ),
                    )

    # --- Doublons ---
    doublons = _detect_duplicates(df, config)

    return {
        "manquantes": manquantes,
        "aberrantes": aberrantes,
        "doublons": doublons,
    }


def _detect_duplicates(df: pd.DataFrame, config: CleanConfig) -> list[IssueRow]:
    """Détecte les doublons exacts et après normalisation."""
    issues: list[IssueRow] = []

    # Doublons exacts : on garde la première occurrence, on signale les suivantes
    dup_mask = df.duplicated(keep="first")
    for idx in df.index[dup_mask]:
        issues.append(IssueRow(
            index=idx, colonne="(toutes colonnes)", valeur_actuelle="",
            type_anomalie="doublon_exact",
            message=f"Ligne {idx} : doublon exact d'une ligne précédente.",
        ))

    # Doublons après normalisation (strip + lower sur colonnes texte)
    df_norm = df.copy()
    for col in df.columns:
        if _is_text_series(df[col]):
            df_norm[col] = df_norm[col].astype(str).str.strip().str.lower()
            df_norm[col] = df_norm[col].replace({"nan": np.nan})
    dup_norm_mask = df_norm.duplicated(keep="first")
    # On ne signale que ceux qui ne sont PAS déjà des doublons exacts
    for idx in df.index[dup_norm_mask & ~dup_mask]:
        issues.append(IssueRow(
            index=idx, colonne="(toutes colonnes)", valeur_actuelle="",
            type_anomalie="doublon_normalise",
            message=f"Ligne {idx} : doublon après normalisation (espaces/casse).",
        ))

    return issues


def detect_duplicate_clusters(
    df: pd.DataFrame, config: CleanConfig
) -> list[list[int]]:
    """Regroupe les doublons en clusters (listes d'index d'origine).

    Le premier élément de chaque cluster est l'occurrence de référence (conservée par défaut).
    """
    groups: dict[tuple[Any, ...], list[Any]] = {}
    df_norm = df.copy()
    for col in df.columns:
        if _is_text_series(df[col]):
            df_norm[col] = df_norm[col].astype(str).str.strip().str.lower()
            df_norm[col] = df_norm[col].replace({"nan": np.nan})

    missing_marker = object()
    for idx, row in df_norm.iterrows():
        values: list[Any] = []
        for value in row.tolist():
            try:
                missing = bool(pd.isna(value))
            except (TypeError, ValueError):
                missing = False
            if missing:
                values.append(missing_marker)
                continue
            try:
                hash(value)
                values.append(value)
            except TypeError:
                values.append(repr(value))
        groups.setdefault(tuple(values), []).append(idx)

    return [indices for indices in groups.values() if len(indices) > 1]


# ============================================================
#  VALIDATION DES CORRECTIONS
# ============================================================

@dataclass
class Edit:
    """Une correction proposée par l'utilisateur."""
    index: int
    colonne: str
    nouvelle_valeur: Any


@dataclass
class ValidationResult:
    """Résultat de la validation d'un lot de corrections."""
    valides: list[Edit]
    erreurs: list[dict[str, str]]  # {"index": ..., "colonne": ..., "message": ...}


def validate_edits(
    edits: list[Edit], df: pd.DataFrame, config: CleanConfig
) -> ValidationResult:
    """Valide des corrections. Les invalides sont refusées individuellement."""
    valides: list[Edit] = []
    erreurs: list[dict[str, str]] = []

    for edit in edits:
        # Vérifier que la colonne existe
        if edit.colonne not in df.columns:
            erreurs.append({
                "index": str(edit.index),
                "colonne": edit.colonne,
                "message": f"La colonne « {edit.colonne } » n'existe pas dans le fichier.",
            })
            continue

        # Vérifier que l'index existe
        if edit.index not in df.index:
            erreurs.append({
                "index": str(edit.index),
                "colonne": edit.colonne,
                "message": f"La ligne {edit.index} n'existe plus dans le fichier.",
            })
            continue

        # Valider la valeur
        err = _validate_value(edit.nouvelle_valeur, edit.colonne, config)
        if err:
            erreurs.append({
                "index": str(edit.index),
                "colonne": edit.colonne,
                "message": err,
            })
        else:
            valides.append(edit)

    return ValidationResult(valides=valides, erreurs=erreurs)


# ============================================================
#  APPLICATION DES CORRECTIONS
# ============================================================

@dataclass
class ChangeEntry:
    """Une entrée du journal des modifications."""
    index: int
    colonne: str
    ancienne_valeur: Any
    nouvelle_valeur: Any
    type_correction: str   # "manuelle" ou "automatique"
    horodatage: str


def apply_edits(
    df: pd.DataFrame,
    edits: list[Edit],
    *,
    type_correction: str = "manuelle",
    change_log: list[ChangeEntry] | None = None,
) -> tuple[pd.DataFrame, list[ChangeEntry]]:
    """Applique les corrections validées et renvoie (nouveau_df, journal).

    Ne modifie PAS le DataFrame d'origine. Chaque correction ne touche qu'une
    cellule précise (index, colonne), jamais une ligne entière.
    """
    df_out = df.copy()
    log = change_log if change_log is not None else []
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    for edit in edits:
        old_val = df_out.at[edit.index, edit.colonne]
        try:
            both_missing = bool(pd.isna(old_val)) and bool(pd.isna(edit.nouvelle_valeur))
        except (TypeError, ValueError):
            both_missing = False
        try:
            equal = old_val == edit.nouvelle_valeur
            unchanged = both_missing or (
                isinstance(equal, (bool, np.bool_)) and bool(equal)
            )
        except (TypeError, ValueError):
            unchanged = both_missing
        if unchanged:
            continue
        df_out.at[edit.index, edit.colonne] = edit.nouvelle_valeur
        log.append(ChangeEntry(
            index=edit.index,
            colonne=edit.colonne,
            ancienne_valeur=old_val,
            nouvelle_valeur=edit.nouvelle_valeur,
            type_correction=type_correction,
            horodatage=now,
        ))

    return df_out, log


def apply_row_deletions(
    df: pd.DataFrame,
    indices: list[int],
    *,
    change_log: list[ChangeEntry] | None = None,
) -> tuple[pd.DataFrame, list[ChangeEntry]]:
    """Supprime les lignes par index et journalise."""
    df_out = df.copy()
    log = change_log if change_log is not None else []
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Garder seulement les indices qui existent
    indices_valides = [i for i in indices if i in df_out.index]
    if not indices_valides:
        return df_out, log

    for idx in indices_valides:
        log.append(ChangeEntry(
            index=idx,
            colonne="(ligne supprimée)",
            ancienne_valeur="",
            nouvelle_valeur="",
            type_correction="automatique",
            horodatage=now,
        ))

    df_out = df_out.drop(index=indices_valides)
    return df_out, log


# ============================================================
#  CORRECTIONS AUTOMATIQUES SÛRES
# ============================================================

def auto_strip_spaces(
    df: pd.DataFrame, columns: list[str] | None = None,
    *, change_log: list[ChangeEntry] | None = None,
) -> tuple[pd.DataFrame, list[ChangeEntry], int]:
    """Supprime les espaces en début/fin de toutes les cellules texte.

    Retourne (nouveau_df, journal, nb_cellules_modifiees).
    """
    df_out = df.copy()
    log = change_log if change_log is not None else []
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cols = columns if columns is not None else list(df.columns)
    count = 0

    for col in cols:
        if col not in df_out.columns:
            continue
        if not _is_text_series(df_out[col]):
            continue
        texte = df_out[col].astype("string")
        stripped = texte.str.strip()
        mask = df_out[col].notna() & texte.ne(stripped).fillna(False)
        for idx in df_out.index[mask.to_numpy(dtype=bool)]:
            log.append(ChangeEntry(
                index=idx,
                colonne=col,
                ancienne_valeur=df_out.at[idx, col],
                nouvelle_valeur=stripped.at[idx],
                type_correction="automatique",
                horodatage=now,
            ))
        df_out.loc[mask, col] = stripped.loc[mask]
        count += int(mask.sum())

    return df_out, log, count


def auto_standardize_case(
    df: pd.DataFrame, col: str, mode: Literal["lower", "upper", "title"],
    *, change_log: list[ChangeEntry] | None = None,
) -> tuple[pd.DataFrame, list[ChangeEntry], int]:
    """Uniformise la casse d'une colonne.

    mode : "lower" (minuscules), "upper" (MAJUSCULES), "title" (Nom Propre).
    """
    df_out = df.copy()
    log = change_log if change_log is not None else []
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    count = 0

    if col not in df_out.columns or not _is_text_series(df_out[col]):
        return df_out, log, 0

    if mode not in ("lower", "upper", "title"):
        raise ValueError(f"Mode de casse non pris en charge : {mode}")
    values = df_out[col].astype("string").str.strip()
    if mode == "lower":
        new_values = values.str.lower()
    elif mode == "upper":
        new_values = values.str.upper()
    else:
        new_values = values.str.title()
    mask = df_out[col].notna() & new_values.ne(df_out[col].astype("string")).fillna(False)
    for idx in df_out.index[mask.to_numpy(dtype=bool)]:
        log.append(ChangeEntry(
            index=idx,
            colonne=col,
            ancienne_valeur=df_out.at[idx, col],
            nouvelle_valeur=new_values.at[idx],
            type_correction="automatique",
            horodatage=now,
        ))
    df_out.loc[mask, col] = new_values.loc[mask]
    count = int(mask.sum())

    return df_out, log, count


def auto_standardize_dates(
    df: pd.DataFrame, col: str, target_format: str = "%Y-%m-%d",
    *, change_log: list[ChangeEntry] | None = None,
) -> tuple[pd.DataFrame, list[ChangeEntry], int]:
    """Standardise les dates d'une colonne vers un format cible.

    Parse chaque valeur avec les formats connus, puis reformate vers target_format.
    Les valeurs non parsables sont laissées inchangées.
    """
    df_out = df.copy()
    log = change_log if change_log is not None else []
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    count = 0

    if col not in df_out.columns:
        return df_out, log, 0

    try:
        datetime.now().strftime(target_format)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Format de date cible invalide : {target_format}") from error
    source = df_out[col]
    text = source.astype("string").str.strip()
    parsed = pd.Series(pd.NaT, index=df_out.index, dtype="datetime64[ns]")
    for date_format, pattern in DATE_PATTERNS:
        matches = text.str.match(pattern, na=False)
        candidate = pd.to_datetime(
            text.where(matches), format=date_format, errors="coerce"
        )
        parsed = parsed.fillna(candidate)
    remaining = source.notna() & parsed.isna()
    if remaining.any():
        parsed = parsed.fillna(pd.to_datetime(
            text.where(remaining), format="mixed", errors="coerce"
        ))
    valid = source.notna() & parsed.notna()
    new_values = parsed.dt.strftime(target_format)
    old_values = source.astype("string")
    mask = valid & new_values.ne(old_values).fillna(False)
    for idx in df_out.index[mask.to_numpy(dtype=bool)]:
        log.append(ChangeEntry(
            index=idx,
            colonne=col,
            ancienne_valeur=source.at[idx],
            nouvelle_valeur=new_values.at[idx],
            type_correction="automatique",
            horodatage=now,
        ))
    df_out.loc[mask, col] = new_values.loc[mask]
    count = int(mask.sum())

    return df_out, log, count


def auto_remove_exact_duplicates(
    df: pd.DataFrame,
    *, change_log: list[ChangeEntry] | None = None,
) -> tuple[pd.DataFrame, list[ChangeEntry], int]:
    """Supprime les doublons exacts (garde la première occurrence).

    Retourne (nouveau_df, journal, nb_lignes_supprimees).
    """
    log = change_log if change_log is not None else []
    dup_mask = df.duplicated(keep="first")
    indices = list(df.index[dup_mask])
    df_out, log = apply_row_deletions(df, indices, change_log=log)
    return df_out, log, len(indices)


# ============================================================
#  EXPORT DU JOURNAL
# ============================================================

def _journal_cell_value(value: Any) -> str:
    """Normalise les valeurs du journal pour affichage et export tabulaire."""
    if pd.isna(value):
        return ""
    return str(value)


def change_log_to_dataframe(change_log: list[ChangeEntry]) -> pd.DataFrame:
    """Convertit le journal des modifications en DataFrame pour affichage/export."""
    if not change_log:
        return pd.DataFrame(columns=[
            "Index", "Colonne", "Ancienne valeur", "Nouvelle valeur",
            "Type de correction", "Horodatage",
        ])
    return pd.DataFrame([
        {
            "Index": e.index,
            "Colonne": e.colonne,
            "Ancienne valeur": _journal_cell_value(e.ancienne_valeur),
            "Nouvelle valeur": _journal_cell_value(e.nouvelle_valeur),
            "Type de correction": e.type_correction,
            "Horodatage": e.horodatage,
        }
        for e in change_log
    ])


# ============================================================
#  UTILITAIRES POUR L'INTERFACE
# ============================================================

def issues_to_dataframe(issues: list[IssueRow]) -> pd.DataFrame:
    """Convertit une liste d'anomalies en DataFrame pour affichage."""
    if not issues:
        return pd.DataFrame(columns=["Index", "Colonne", "Valeur actuelle", "Type", "Message"])
    return pd.DataFrame([
        {
            "Index": i.index,
            "Colonne": i.colonne,
            "Valeur actuelle": (
                "" if pd.isna(i.valeur_actuelle) else str(i.valeur_actuelle)
            ),
            "Type": i.type_anomalie,
            "Message": i.message,
        }
        for i in issues
    ])


def extract_edits_from_editor(
    edited_rows: dict[int, dict[str, Any]],
    original_df: pd.DataFrame,
) -> list[Edit]:
    """Extrait les corrections depuis le résultat edited_rows de st.data_editor.

    st.data_editor renvoie un dict {row_position: {col_name: new_value}}
    où row_position est la position dans le DataFrame affiché (pas l'index d'origine).
    On utilise original_df pour mapper vers l'index d'origine.
    """
    edits: list[Edit] = []
    for row_pos, changes in edited_rows.items():
        if row_pos < 0 or row_pos >= len(original_df):
            continue
        original_index = original_df.index[row_pos]
        for col_name, new_val in changes.items():
            edits.append(Edit(
                index=original_index,
                colonne=col_name,
                nouvelle_valeur=new_val,
            ))
    return edits
