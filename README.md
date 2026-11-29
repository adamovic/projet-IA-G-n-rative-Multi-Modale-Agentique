# MaintiDoc

MaintiDoc extrait le texte d’un PDF et répond aux questions avec Ollama. L’interface Streamlit affiche la réponse et les extraits classés avec leurs numéros de page.

## Compte rendu d’exécution

**Adam ELMERABET · Groupe G4 · IA Générative Multi Modale**

[Ouvrir le compte rendu d’exécution (PDF)](./Compte-rendu-execution-MaintiDoc.pdf)

Le PDF présente les scénarios Streamlit, les tests automatisés et deux réponses réellement générées par Qwen. Il compare ces réponses à l’équation de la page 4 du document d’exemple.

## Démarrage local

Créer un environnement Python 3.11, installer les dépendances et démarrer Ollama. Depuis la racine du dépôt, télécharger le modèle puis lancer Streamlit.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull qwen2.5:1.5b
.\.venv\Scripts\python.exe -m streamlit run ui/app.py
```

L’application charge le PDF d’exemple lorsqu’aucun fichier n’est importé. Le parcours de question-réponse traite le texte du PDF en mémoire. PostgreSQL et pgvector peuvent être vérifiés séparément.

```powershell
docker compose up -d --wait
.\.venv\Scripts\python.exe scriptserify_phase1.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
