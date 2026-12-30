# MaintiDoc

MaintiDoc répond aux questions d'un technicien à partir d'un document PDF : texte, tableaux et images. Un agent choisit l'outil de recherche, et chaque réponse s'affiche avec les extraits et les pages consultés.

**Adam ELMERABET · Groupe G4 · IA Générative Multi Modale · EMSI**

![MaintiDoc retrouve et explique le schéma de l'attention multi-têtes](docs/captures/resultat-final-image.jpg)

## Sommaire

1. [Choix du document](#étape-1--choix-du-document)
2. [Extraction et indexation](#étape-2--extraction-et-indexation)
3. [Traitement des images](#étape-3--traitement-des-images)
4. [Question-réponse](#étape-4--question-réponse)
5. [Interface utilisateur](#étape-5--interface-utilisateur)
6. [Agent](#étape-6--agent)
7. [Résultat final](#résultat-final)
8. [Problèmes rencontrés et solutions](#problèmes-rencontrés-et-solutions)
9. [Démarrage local](#démarrage-local)
10. [Limites et améliorations futures](#limites-et-améliorations-futures)

## Architecture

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

Ce compte rendu couvre la première partie du projet, le RAG agentique multimodal. Les essais ont été réalisés le 30 décembre 2026 sous Windows 11, avec Python 3.11, sur processeur (16 Go de RAM, sans GPU). Les réponses citées ont été générées par Qwen 2.5 1.5B.

## Étape 1 : choix du document

**Objectif.** Choisir un PDF qui contient du texte, des images et des tableaux.

Le document est l'article « Attention Is All You Need » (Vaswani et al., 2017), recommandé dans la consigne. Il compte 11 pages. Il se trouve dans `data/documents/`.

![Pages 1, 3 et 8 de l'article](docs/captures/etape1-document.jpg)

*Figure 1. Pages 1, 3 et 8 : du texte, un schéma et un tableau.*

## Étape 2 : extraction et indexation

**Objectif.** Extraire le contenu avec LlamaIndex, calculer des embeddings open source et les stocker dans PGVector.

- `ingestion/pdf_reader.py` est un lecteur LlamaIndex. Il sépare le texte, les tableaux et les images, et garde leur numéro de page.
- `ingestion/indexer.py` découpe le texte en passages, calcule les embeddings avec `nomic-embed-text` et les enregistre dans PostgreSQL.

![Tableau 2 dans le PDF](docs/captures/etape2-tableau-original.jpg)

*Figure 2. Tableau 2 de l'article, page 8, dans le PDF.*

Extrait du même tableau après extraction :

| Model | BLEU EN-DE | BLEU EN-FR | Training Cost (FLOPs) |
|---|---|---|---|
| ConvS2S Ensemble [8] | 26.36 | 41.29 | 7.7·10^19 1.2·10^21 |
| Transformer (base model) | 27.3 | 38.1 | 3.3·10^18 |
| Transformer (big) | 28.4 | 41.0 | 2.3·10^19 |

Les en-têtes sont regroupés ici pour la lecture. Les deux coûts d'entraînement restent dans la même colonne.

**Résultat.** Contenu de l'index PGVector pour l'article :

| Type | Éléments | Pages | Dimension |
|---|---|---|---|
| Passages de texte | 32 | 1 à 11 | 768 |
| Tableaux | 3 | 6, 8, 9 | 768 |
| Descriptions d'images | 3 | 3, 4, 4 | 768 |
| Images (CLIP) | 3 | 3, 4, 4 | 512 |

La première indexation a pris environ deux minutes. Le document n'est pas indexé une seconde fois.

## Étape 3 : traitement des images

**Objectif.** Représenter les images avec CLIP et les décrire pour pouvoir les interroger.

![Les trois images extraites](docs/captures/etape3-images-extraites.jpg)

*Figure 3. Les trois images extraites : figure 1, figure 2 (gauche) et figure 2 (droite) de l'article.*

CLIP ViT-B-32 (`embeddings/clip.py`) calcule un vecteur par image et propose son type parmi sept étiquettes :

| Image | Page | Type selon CLIP | Score |
|---|---|---|---|
| Figure 1, architecture du Transformer | 3 | Schéma d'architecture | 0,988 |
| Figure 2 (gauche), Scaled Dot-Product Attention | 4 | Schéma d'architecture | 0,862 |
| Figure 2 (droite), Multi-Head Attention | 4 | Schéma d'architecture | 0,953 |

Qwen rédige ensuite une description en français à partir de la légende et du texte voisin. Exemple obtenu pour la figure 1 :

> Cette image illustre la structure d'un modèle basé sur le Transformer, qui utilise une architecture comprenant des couches de self-attention et de connecteurs pointus, séparées en deux parties pour l'encodage et le décodage, respectivement.

L'idée générale est juste, mais « connecteurs pointus » est une mauvaise traduction de *point-wise, fully connected*.

## Étape 4 : question-réponse

**Objectif.** Retrouver les bons passages et répondre avec un LLM open source.

Le pipeline (`rag/pipeline.py`) suit ces étapes :

1. Il compare la question au document et la refuse si rien ne s'en approche.
2. Il cherche dans PGVector avec la question d'origine et sa traduction en anglais.
3. Qwen 2.5 1.5B, exécuté par Ollama, répond à partir des extraits trouvés.

![Question hors document refusée et réponse sur le score BLEU](docs/captures/etape4-reponse-sourcee.jpg)

*Figure 4. Une question hors document est refusée. La suivante reçoit une réponse avec sa page.*

![Extraits de la page 8 utilisés pour la réponse](docs/captures/etape4-extraits-consultes.jpg)

*Figure 5. Extraits consultés pour cette réponse. Le premier passage confirme la valeur 28.4.*

## Étape 5 : interface utilisateur

**Objectif.** Charger un PDF, poser des questions et afficher les réponses.

L'interface Streamlit (`ui/app.py`) indexe le PDF importé, garde l'historique de la conversation et affiche les pages consultées. Elle signale aussi les pages ou les nombres absents des extraits.

![Import d'une fiche de pompe et réponse sur le voyant orange](docs/captures/etape5-import-pdf.jpg)

*Figure 6. Import d'un second PDF, une fiche de pompe **fictive** créée pour le test. La réponse est juste, mais Qwen écrit « pompier » au lieu de « pompe ».*

## Étape 6 : agent

**Objectif.** Laisser l'agent choisir son outil de recherche avec LangChain.

L'agent (`agents/document_agent.py`) dispose de trois outils :

| Outil | Usage |
|---|---|
| `rechercher_texte` | Définitions, explications et procédures |
| `rechercher_tableaux` | Valeurs chiffrées et comparaisons |
| `rechercher_images` | Figures, schémas et photos |

Il reformule la question, appelle l'outil choisi, puis rédige la réponse. Il tient compte des échanges précédents : après la question sur le voyant orange, « Et le voyant rouge ? » a bien été compris.

![Outil choisi par l'agent et extrait consulté](docs/captures/etape6-outil-agent.jpg)

*Figure 7. L'interface indique l'outil choisi, la requête reformulée et l'extrait consulté.*

## Résultat final

La capture en haut de cette page montre le parcours complet : l'agent choisit la recherche d'images, retrouve la figure 2 (droite) page 4, l'affiche et l'explique.

### Réponses de l'agent

| Question | Outil choisi | Réponse obtenue | Vérification |
|---|---|---|---|
| Quel score BLEU obtient le Transformer (big) de l'anglais vers l'allemand ? | Tableaux | 28.4 | Correct, p. 8 |
| Combien de couches contient l'encodeur ? | Texte | 6 couches identiques | Correct, p. 2 |
| Quel est le coût d'entraînement du modèle de base ? | Texte | 3.3·10^18 FLOPs | Correct, tableau 2, p. 8 |
| Montre le schéma de l'attention multi-têtes et explique-le. | Images | Figure 2 (droite) et explication | Bonne figure, p. 4 ; « query » est mal traduit par « question » |
| Quelle est la pression maximale de la pompe hydraulique ? | Aucun | Refus : information absente | Correct |

Les réponses ont pris de 20 à 50 secondes, et environ 7 secondes pour un refus.

### Tests automatisés

Les 10 tests passent. Ils couvrent l'extraction du texte, des tableaux et des images, le pipeline RAG, l'agent et l'interface. Le modèle de langage y est simulé : les vraies réponses sont celles du tableau ci-dessus.

## Problèmes rencontrés et solutions

| Problème | Cause | Solution |
|---|---|---|
| Lignes des tableaux fusionnées | Tableaux presque sans filets | Lignes et colonnes reconstruites d'après la position des mots |
| Bonne page trouvée pour 5 questions sur 8 en français | Modèle d'embeddings surtout anglophone | Recherche ajoutée en anglais : 8 sur 8 sur les mêmes questions |
| Aucun outil appelé par l'agent | Qwen 1.5B répond sans chercher | Choix de l'outil imposé par un schéma JSON |
| « 100 bar » inventé pour une question hors document | Le modèle répond même sans information | Refus sous un seuil de similarité |
| « 0 bar » au lieu de 210 bar sur la fiche fictive | L'outil texte ignorait les tableaux | L'outil texte cherche maintenant dans tout le document |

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

## Version précédente

Le [compte rendu PDF](./Compte-rendu-execution-MaintiDoc.pdf) décrit la première version de MaintiDoc, qui cherchait par mots-clés dans le texte.
