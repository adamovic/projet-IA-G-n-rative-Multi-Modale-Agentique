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

## Compte rendu de l'étape 1

**Adam ELMERABET · Groupe G4 · IA Générative Multi Modale · EMSI**

Essais réalisés le 30 décembre 2026 sous Windows 11, avec Python 3.11, sur processeur (16 Go de RAM, sans GPU). Les réponses citées ont été générées par Qwen 2.5 1.5B.

### Déroulement d'une question

1. L'application compare la question au document et la refuse si rien ne s'en approche.
2. L'agent choisit un outil (texte, tableaux ou images) et reformule la question si elle dépend de la précédente.
3. La recherche se fait dans PGVector, avec la question d'origine et sa traduction en anglais.
4. Qwen rédige la réponse à partir des extraits trouvés.
5. L'interface affiche la réponse, les pages et les extraits. Elle signale les pages ou les nombres absents de ces extraits.

### Extraction et indexation

| Document | Pages | Passages | Tableaux | Images |
|---|---|---|---|---|
| Attention is all you need | 11 | 32 | 3 (p. 6, 8, 9) | 3 (p. 3, 4, 4) |

La première indexation a pris environ deux minutes. Le document n'est pas indexé une seconde fois.

### Captures

**Capture 1. Question hors document refusée, puis réponse tirée du tableau 2, page 8.**

![Question hors document refusée et réponse sur le score BLEU](docs/captures/01-questions-reponses.jpg)

**Capture 2. Recherche d'image : l'agent retrouve la figure 2 (droite), page 4.**

![Schéma de l'attention multi-têtes affiché avec son explication](docs/captures/02-recherche-image.jpg)

**Capture 3. Extraits consultés pour la question sur le score BLEU. Le premier passage confirme la valeur 28.4.**

![Extraits de la page 8 utilisés pour la réponse](docs/captures/03-extraits-consultes.jpg)

### Questions posées à l'agent

| Question | Outil choisi | Réponse obtenue | Vérification |
|---|---|---|---|
| Quel score BLEU obtient le Transformer (big) de l'anglais vers l'allemand ? | Tableaux | 28.4 | Correct, p. 8 |
| Combien de couches contient l'encodeur ? | Texte | 6 couches identiques | Correct, p. 2 |
| Quel est le coût d'entraînement du modèle de base ? | Texte | 3.3·10^18 FLOPs | Correct, tableau 2, p. 8 |
| Montre le schéma de l'attention multi-têtes et explique-le. | Images | Figure 2 (droite) et explication | Bonne figure, p. 4 ; « query » est mal traduit par « question » |
| Quelle est la pression maximale de la pompe hydraulique ? | Aucun | Refus : information absente | Correct |

Les réponses ont pris de 20 à 50 secondes, et environ 7 secondes pour un refus.

L'import d'un second PDF a été essayé avec une fiche de pompe **fictive**, créée pour le test. L'agent a bien expliqué le voyant orange, mais il a ajouté une consigne absente de la fiche pour le voyant rouge (voir les limites).

### Tests automatisés

Les 10 tests passent. Ils couvrent l'extraction du texte, des tableaux et des images, le pipeline RAG, l'agent et l'interface. Le modèle de langage y est simulé : les vraies réponses sont celles du tableau ci-dessus.

### Problèmes rencontrés et solutions

| Problème | Cause | Solution |
|---|---|---|
| Lignes des tableaux fusionnées | Tableaux presque sans filets | Lignes et colonnes reconstruites d'après la position des mots |
| Bonne page trouvée pour 5 questions sur 8 en français | Modèle d'embeddings surtout anglophone | Recherche ajoutée en anglais : 8 sur 8 sur les mêmes questions |
| Aucun outil appelé par l'agent | Qwen 1.5B répond sans chercher | Choix de l'outil imposé par un schéma JSON |
| « 100 bar » inventé pour une question hors document | Le modèle répond même sans information | Refus sous un seuil de similarité |
| « 0 bar » au lieu de 210 bar sur la fiche fictive | L'outil texte ignorait les tableaux | L'outil texte cherche maintenant dans tout le document |

### Version précédente

Le [compte rendu PDF](./Compte-rendu-execution-MaintiDoc.pdf) décrit la première version de MaintiDoc, qui cherchait par mots-clés dans le texte.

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
