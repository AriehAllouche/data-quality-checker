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
- 🧹 **Nettoyage interactif** — correction des cellules, détection des doublons et suivi du score en direct
- 📤 **Export du fichier nettoyé** — CSV compatible Excel en France ou classeur Excel

## 🚀 Lancement

### Interface web (recommandé)
```bash
python -m pip install -r requirements.txt
streamlit run data_quality.py --server.address 0.0.0.0 --server.port 5000
```

### Ligne de commande
```bash
python data_quality.py mon_fichier.csv
```

### Tests
```bash
python -m pytest -q
```

L'interface guide l'utilisateur pour configurer les colonnes obligatoires, uniques et leur type, puis présente les anomalies dans trois onglets de correction. Les corrections invalides sont signalées cellule par cellule sans bloquer les corrections valides. Le bouton **Réinitialiser les corrections** restaure les données importées.

## 🛠️ Stack technique

Python • Pandas • Streamlit • ReportLab • OpenPyXL • Matplotlib • Seaborn

