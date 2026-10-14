# Lancer le projet sur Replit

- Application web : `streamlit run data_quality.py --server.address 0.0.0.0 --server.port 5000`
- Analyse en ligne de commande : `python data_quality.py <fichier.csv|fichier.xlsx>`
- Tests : `python -m pytest -q`
- Dépendances Python : `python -m pip install -r requirements.txt`

L'application accepte les fichiers CSV et Excel. Les données importées restent dans la session Streamlit ; les corrections sont appliquées à une copie et le fichier d'origine n'est pas modifié.
