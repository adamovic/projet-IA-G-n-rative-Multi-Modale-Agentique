# MaintiDoc

MaintiDoc répond aux questions d'un technicien à partir d'un document PDF : texte, tableaux et images. Un agent choisit l'outil de recherche, et chaque réponse s'affiche avec les extraits et les pages consultés.

## Étape 1 : RAG agentique multimodal

| Travail demandé | Réalisation |
|---|---|
| 1. Document | `data/documents/Attention is all you need.pdf` |
| 2. Extraction et indexation | Lecteur LlamaIndex (`ingestion/pdf_reader.py`), embeddings `nomic-embed-text`, stockage PGVector (`ingestion/indexer.py`) |
| 3. Images | CLIP ViT-B-32 (`embeddings/clip.py`) et descriptions en français indexées comme du texte |
| 4. Question-réponse | `rag/pipeline.py` avec Qwen 2.5 1.5B via Ollama |
| 5. Interface | `ui/app.py` (Streamlit) |
| 6. Agent | `agents/document_agent.py` (LangChain, trois outils : texte, tableaux, images) |

```mermaid
flowchart LR
    PDF --> L[Lecteur LlamaIndex]
    L -->|texte, tableaux| N[nomic-embed-text]
    L -->|images| C[CLIP]
    L -->|légende et contexte| Q1[Description par Qwen] --> N
    N --> PG[(PGVector)]
    C --> PG
    U[Question] --> A[Agent LangChain] --> T{Outil} --> PG
    PG --> Q2[Réponse de Qwen avec pages]
```

## Compte rendu d’exécution

**Adam ELMERABET · Groupe G4 · IA Générative Multi Modale**

[Ouvrir le compte rendu d’exécution (PDF)](./Compte-rendu-execution-MaintiDoc.pdf)

Le PDF présente les scénarios Streamlit, les tests automatisés et deux réponses réellement générées par Qwen. Il compare ces réponses à l’équation de la page 4 du document d’exemple.

Ce compte rendu décrit la version précédente (recherche par mots-clés dans le texte).

## Démarrage local

Prérequis : Python 3.11, Docker Desktop et Ollama. Depuis la racine du dépôt :

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull qwen2.5:1.5b
ollama pull nomic-embed-text
docker compose up -d --wait
.\.venv\Scripts\python.exe -m streamlit run ui/app.py --server.port 8517
```

Le premier chargement d'un PDF l'indexe (environ deux minutes pour l'article d'exemple sur processeur) et télécharge CLIP si besoin. Les chargements suivants réutilisent l'index.

Tests :

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/verify_phase1.py
```

## Limites et améliorations futures

- **Descriptions d'images.** Qwen 2.5 1.5B ne voit pas les images. Il rédige la description à partir de la légende et du texte voisin ; seul CLIP analyse l'image. Un modèle de vision (par exemple Qwen2.5-VL) décrirait aussi le contenu visuel.
- **Choix de l'outil.** Ce petit modèle n'appelle pas ses outils spontanément. L'agent lui impose donc un choix structuré, avec un seul outil par question.
- **Réponses.** Qwen peut se tromper même avec les bons extraits. Lors des essais, il a par exemple ajouté une consigne absente de la fiche consultée (« réduire la vitesse de rotation »). L'interface signale les pages et les nombres absents des extraits, mais pas ce type d'ajout : il faut relire les extraits avant toute intervention.
- **Questions hors document.** Elles sont refusées sous une similarité de 0,60 (`MIN_SIMILARITY`), seuil réglé sur quelques questions de l'article d'exemple.
- **Équations et PDF scannés.** Les équations sont extraites comme du texte brut, et il n'y a pas d'OCR.
