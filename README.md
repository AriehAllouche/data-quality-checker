# 🔍 Data Quality Checker

Outil d'analyse de qualité des données conçu pour les profils 
métiers et techniques.
Analysez n'importe quel fichier CSV ou Excel en quelques secondes 
et obtenez un rapport complet de qualité.

## ✨ Fonctionnalités

- ✅ **Complétude** — détection des données manquantes par colonne
- 🔁 **Unicité** — détection des doublons et colonnes à contrainte unique
- 🔍 **Cohérence** — outliers, formats mixtes, espaces superflus, casse incohérente
- 🟢🟡🔴 **Feux tricolores** — niveau de criticité immédiatement visible
- 💡 **Recommandations métier** — actions concrètes en langage non-technique
- 📊 **Score de qualité global** — pondéré complétude/unicité/cohérence
- 🗂️ **Cartographie des données** — dictionnaire technique et fonctionnel 
  exportable en Excel (Data Owner, RGPD, Règles de gestion)
- 📄 **Export PDF** — rapport structuré avec page de garde et résumé exécutif
- 📥 **Export Excel** — livrable de gouvernance prêt à partager

## 🚀 Lancement

### Interface web (recommandé)
```bash
pip install -r requirements.txt
streamlit run data_quality.py
```

### Ligne de commande
```bash
python data_quality.py mon_fichier.csv
```

## 🛠️ Stack technique

Python • Pandas • Streamlit • ReportLab • OpenPyXL • Matplotlib • Seaborn

## 📁 Fichier de test

Un fichier CSV d'exemple est disponible dans `sample_data/exemple.csv`
pour tester l'application directement.
