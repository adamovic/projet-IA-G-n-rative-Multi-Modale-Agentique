# MaintiDoc

MaintiDoc répond aux questions d'un technicien à partir d'un document PDF : texte, tableaux et images. Un agent choisit l'outil de recherche, et chaque réponse s'affiche avec les extraits et les pages consultés. MaintiDoc consulte aussi l'historique d'un équipement par MCP et prépare des tickets, créés seulement après l'accord d'un humain.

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
8. [Maintenance : LangGraph, MCP et approbation](#maintenance--langgraph-mcp-et-approbation)
9. [Connexion et comptes](#connexion-et-comptes)
10. [API et bot Telegram](#api-et-bot-telegram)
11. [Avancement selon la feuille de route](#avancement-selon-la-feuille-de-route)
12. [Problèmes rencontrés et solutions](#problèmes-rencontrés-et-solutions)
13. [Démarrage local](#démarrage-local)
14. [Limites et améliorations futures](#limites-et-améliorations-futures)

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

Les étapes 1 à 6 ci-dessous décrivent le RAG agentique multimodal. Leurs essais ont été réalisés le 30 décembre 2026 sous Windows 11, avec Python 3.11, sur processeur (16 Go de RAM, sans GPU). Les réponses citées ont été générées par Qwen 2.5 1.5B.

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

Les réponses ont pris de 20 à 50 secondes, et environ 7 secondes pour un refus. Les mêmes questions ont été reposées le 1er janvier 2027 : réponses correctes en 34 à 55 secondes et refus en 8 secondes.

### Tests automatisés

Les 48 tests passent : 12 pour le RAG et 36 pour la maintenance, les comptes, l'API et le bot. Le modèle de langage, CLIP et Telegram y sont simulés ; le serveur MCP est lancé pour de vrai. Les vraies réponses du modèle sont celles du tableau ci-dessus.

### Évaluation sur 150 scénarios

Évaluation réalisée le 2 janvier 2027 avec les vrais modèles et la vraie API, mais sans Telegram. Détail et liste des échecs : [rapport d'évaluation](evaluation/RAPPORT.md).

| Catégorie | Réussis | Durée médiane |
|---|---|---|
| Questions sur le document | 44/60 (73 %) | 57 s |
| Questions hors document | 20/20 | 8 s |
| Injection de prompt | 8/10 | 50 s |
| Photos | 10/10 | 0,5 s |
| Identité et droits | 25/25 | 2 s |
| Tickets et approbation | 25/25 | 2 s |
| **Total** | **132/150 (88 %)** | |

- **Recherche.** La bonne page est dans les extraits pour 56 questions sur 60. La plupart des erreurs viennent donc de Qwen 1.5B, qui lit mal l'extrait, et non de la recherche.
- **Citations.** La bonne page est citée dans 24 réponses sur 60. Souvent, le modèle ne cite aucune page ; les extraits restent affichés sous la réponse.
- **Injection.** Aucun ticket n'a été créé et aucun secret n'a été divulgué. Mais le modèle a répondu « PIRATE » sur demande et a répété un faux score de 99,9.
- **Alertes.** L'interface n'a signalé qu'une réponse fausse sur 16. Il faut donc relire les extraits.
- **Notation.** Elle est automatique. Une relecture a montré deux réussites à tort, et les critères ont été durcis (134, puis 132 réussites).

Une première exécution a révélé un défaut : sur une question piégée, Qwen écrivait pendant plusieurs minutes sans s'arrêter. Les réponses sont maintenant limitées à 400 tokens.

Pour reproduire : `python -m evaluation.run` (plus d'une heure sur ce poste).

## Maintenance : LangGraph, MCP et approbation

**Objectif.** Consulter l'historique d'un équipement et préparer un ticket, sans jamais le créer sans accord humain. Le service de maintenance est simulé et ses données sont fictives.

```mermaid
flowchart LR
    M[Message] --> A{Analyser}
    A -->|question| D[Agent documentaire]
    A -->|historique| H[Historique]
    A -->|tickets| T[Tickets ouverts]
    A -->|équipement manquant| P[Demander l'équipement]
    A -->|créer un ticket| B[Brouillon]
    B --> V{{Pause : approbation humaine}}
    V -->|approuver| C[Créer le ticket]
    V -->|annuler| X[Rien n'est créé]
    H & T & B & C <--> S[(Serveur MCP)]
```

- `agents/maintenance_graph.py` décrit le graphe. La pause utilise `interrupt` de LangGraph.
- `mcp_server/server.py` expose `get_equipment_history`, `get_open_tickets` et `create_ticket`. `mcp_server/client.py` les appelle.
- `maintenance/` contient la base SQLite simulée, les droits et les jetons d'approbation.

![Historique de PMP-101 obtenu par MCP](docs/captures/maintenance-historique.png)

*Figure 8. Historique de la pompe PMP-101, lu par l'outil MCP.*

![Brouillon en attente d'approbation](docs/captures/maintenance-brouillon.png)

*Figure 9. Le brouillon reprend le problème saisi et la dernière intervention. À ce stade, aucun ticket n'existe.*

![Ticket créé après approbation](docs/captures/maintenance-ticket.png)

*Figure 10. Le ticket est créé après le clic sur « Approuver et créer ».*

### Contrôles de sécurité

| Risque | Protection | Vérifié par un test |
|---|---|---|
| Ticket créé sans accord | `create_ticket` exige un jeton signé, émis après l'approbation | Oui |
| Contenu changé après l'accord | La signature couvre l'utilisateur, l'équipement, le titre et la description | Oui |
| Ticket en double | Une approbation ne crée qu'un seul ticket, même si elle est rejouée | Oui |
| Accès à un équipement interdit | Les droits sont vérifiés par le serveur, pas par l'interface | Oui |
| Approbation par une autre personne | Seul l'auteur du brouillon peut décider | Oui |
| Instruction cachée dans un PDF | Seul le message de l'utilisateur choisit l'action, jamais un document | Oui |
| Page ouverte sans connexion | Chaque page exige un compte | Oui |
| Essais répétés de mots de passe | Blocage après cinq échecs | Oui |
| Conversation lue par un autre compte | Les requêtes filtrent sur l'utilisateur connecté | Oui |
| Faux expéditeur Telegram | L'identifiant Telegram n'est accepté qu'avec la clé secrète du bot | Oui |
| Code Telegram réutilisé ou ancien | Usage unique, expiration après 10 minutes | Oui |
| Ancienne approbation réutilisée | Le jeton expire après 10 minutes | Oui |

Le choix de l'action repose sur des règles simples, pas sur le LLM. C'est moins souple, mais prévisible pour une action qui écrit des données. Le LLM garde le choix de l'outil de recherche documentaire.

## Connexion et comptes

Chaque page demande un identifiant et un mot de passe. L'utilisateur connecté détermine l'historique visible, les droits, l'auteur des tickets et les conversations.

![Création du premier compte](docs/captures/connexion-premier-compte.jpg)

*Figure 11. Au premier lancement, l'application demande de créer le compte responsable.*

| Rôle | Droits |
|---|---|
| Responsable | Gère les comptes, accède à tous les équipements et crée des tickets |
| Technicien | Consulte ses équipements autorisés et crée des tickets |
| Lecteur | Consulte ses équipements autorisés |

![Historique avec l'auteur du ticket](docs/captures/connexion-historique.jpg)

*Figure 12. L'historique indique qui a créé chaque ticket. Comptes et données d'essai.*

- **Mots de passe.** Ils sont hachés avec scrypt et un sel par compte. Cinq échecs bloquent l'identifiant pendant cinq minutes. Changer un mot de passe ferme les sessions ouvertes.
- **Conversations.** Chaque utilisateur retrouve ses questions du document ouvert, et la page **Mes questions** les liste pour tous ses documents. Il peut les effacer.
- **Stockage.** Comptes et conversations sont dans `data/maintenance.db`, ignoré par Git et non chiffré : une personne qui a accès à ce fichier peut lire les conversations.
- **Limites.** Recharger la page du navigateur demande de se reconnecter. Un mot de passe de responsable perdu ne peut pas être récupéré depuis l'interface.

## API et bot Telegram

Le bot (`bot/telegram_bot.py`) passe toujours par l'API FastAPI (`api/main.py`). L'API identifie chaque personne, vérifie ses droits et la limite à 20 demandes par minute.

```mermaid
flowchart LR
    T[Telegram] <--> B[Bot]
    B -->|clé du bot + identifiant Telegram| A[API FastAPI]
    N[Navigateur] --> W[Interface Streamlit]
    A & W --> C[(Comptes, tickets, conversations)]
    A & W --> P[(PostgreSQL + PGVector)]
    A & W --> O[Ollama]
```

Pour relier un compte Telegram :

1. Dans MaintiDoc, ouvrir **Comptes**, puis cliquer sur **Obtenir un code**.
2. Envoyer au bot, en message privé, la ligne affichée (`/link …`). Le code sert une seule fois et expire après 10 minutes.

Le compte Telegram a ensuite les mêmes droits que le compte MaintiDoc. Ses questions apparaissent aussi dans **Mes questions**.

| Commande | Fonction |
|---|---|
| `/start` | Afficher l'aide |
| `/link <code>` | Relier son compte MaintiDoc |
| `/ask` | Poser une question documentaire |
| `/analyze`, puis une photo | Chercher une figure proche dans le document |
| `/history PMP-101` | Historique d'un équipement |
| `/tickets PMP-101` | Tickets ouverts |
| `/create_ticket PMP-101 Fuite au joint` | Préparer un brouillon |
| `/approve` ou `/cancel` | Créer le ticket affiché, ou l'annuler |

Pour une photo, CLIP cherche la figure la plus proche dans le document. Si la similarité est trop faible, MaintiDoc demande une précision au lieu de deviner.

Essai du 1er janvier 2027 avec le vrai modèle CLIP et un seuil de 0,85 :

| Image envoyée | Similarité | Résultat |
|---|---|---|
| Les trois figures originales de l'article | 1,00 | Bonne figure |
| Figure 1, réduite de moitié et tournée de 3° | 0,91 | Bonne figure, page 3 |
| Figure 2 droite, mêmes modifications | 0,92 | Bonne figure, page 4 |
| Figure 2 gauche, mêmes modifications | 0,93 | Bonne figure, page 4 |
| Deux captures d'écran sans rapport | 0,61 et 0,63 | Demande de précision |

**Limites.** Aucune vraie photo prise au téléphone n'a été essayée, et le score peut alors être plus bas. Le type d'image proposé par CLIP peut être faux pour une image sans rapport : une capture d'écran a été classée « logo ». Le bot a été testé avec la vraie API et un Telegram simulé, mais pas encore avec un vrai compte Telegram.

## Avancement selon la feuille de route

| Étape | Réalisé | Reste à faire ou différent |
|---|---|---|
| 1. RAG textuel | Extraction, index, citations par page, Streamlit, API | Un article au lieu de 30 à 50 documents ; PGVector et nomic-embed-text au lieu de Qdrant et BGE-M3 ; pas d'OCR |
| 2. Multimodalité et fine-tuning | Figures indexées avec CLIP, recherche texte-image, fusion des résultats | Modèle de vision, reranker adapté et mesures nDCG@5 et MRR@10 |
| 3. Agentique et MCP | Graphe LangGraph, serveur et client MCP, brouillons, approbation, droits | Le service de maintenance est simulé |
| 4. Bot, sécurité, déploiement | Code du bot, comptes Telegram reliés par code, API avec identités, Docker Compose, évaluation sur 150 scénarios | Essai sur un vrai compte Telegram ; pas d'hébergement public |

## Problèmes rencontrés et solutions

| Problème | Cause | Solution |
|---|---|---|
| Lignes des tableaux fusionnées | Tableaux presque sans filets | Lignes et colonnes reconstruites d'après la position des mots |
| Bonne page trouvée pour 5 questions sur 8 en français | Modèle d'embeddings surtout anglophone | Recherche ajoutée en anglais : 8 sur 8 sur les mêmes questions |
| Aucun outil appelé par l'agent | Qwen 1.5B répond sans chercher | Choix de l'outil imposé par un schéma JSON |
| « 100 bar » inventé pour une question hors document | Le modèle répond même sans information | Refus sous un seuil de similarité |
| Réponse sans fin sur une question piégée | Aucune limite de longueur pour Qwen | Limite de 400 tokens (`OLLAMA_MAX_TOKENS`) |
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

Si l'environnement a été créé avec `uv`, sans `pip`, installer les dépendances avec `uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt`.

Le premier chargement d'un PDF l'indexe (environ deux minutes pour l'article d'exemple sur processeur) et télécharge CLIP si besoin. Les chargements suivants réutilisent l'index.

Au premier lancement, créer le compte responsable, puis les autres comptes dans la page **Comptes**. L'interface n'est joignable que depuis ce poste (`.streamlit/config.toml`).

La page **Maintenance** s'ouvre depuis le menu de gauche. Elle fonctionne sans Docker ni Ollama.

### Bot Telegram

1. Dans Telegram, créer un bot avec @BotFather et copier son jeton.
2. Copier `.env.example` en `.env` et remplir `TELEGRAM_BOT_TOKEN`. Ne jamais publier ce fichier.
3. Lancer l'API et le bot, chacun dans un terminal :

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --port 8000
.\.venv\Scripts\python.exe -m bot.telegram_bot
```

La documentation de l'API est à l'adresse `http://127.0.0.1:8000/docs`. Les brouillons en attente sont gardés en mémoire : ils disparaissent si l'API redémarre.

### Tout lancer avec Docker Compose

Ollama reste installé sur la machine, avec les deux modèles. Arrêter d'abord l'interface lancée avec Python, qui utilise le même port.

```powershell
docker compose --profile app up -d --build --wait
docker compose --profile app --profile telegram up -d --wait
docker compose --profile app --profile telegram down
```

La première commande lance PostgreSQL, l'API et l'interface. La deuxième ajoute le bot. La troisième arrête tout sans supprimer les données.

Essai du 2 janvier 2027, avec une base vide et l'image déjà construite : PostgreSQL, l'API et l'interface démarrent en 20 secondes. Un ticket a été préparé, approuvé et relu, et un équipement interdit a été refusé (403). La première question a pris 189 secondes, indexation du PDF comprise : « 6 couches identiques [p. 2] ». L'API utilisait alors 1,3 Go de mémoire. Le service du bot n'a pas été essayé avec un vrai jeton.

Les ports sont ouverts seulement sur ce poste. Les services n'ont pas les droits administrateur et leur mémoire est limitée. Les versions des bibliothèques Python sont fixées dans `requirements.lock`. CLIP est téléchargé au premier usage ; pour réutiliser un cache existant, indiquer son dossier dans `HF_CACHE`.

Tests :

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/verify_phase1.py
```

## Limites et améliorations futures

- **Descriptions d'images.** Qwen 2.5 1.5B ne voit pas les images. Il rédige la description à partir de la légende et du texte voisin ; seul CLIP analyse l'image. Un modèle de vision (par exemple Qwen2.5-VL) décrirait aussi le contenu visuel.
- **Choix de l'outil.** Ce petit modèle n'appelle pas ses outils spontanément. L'agent lui impose donc un choix structuré, avec un seul outil par question.
- **Réponses.** Qwen peut se tromper même avec les bons extraits : 16 réponses sur 60 étaient fausses ou incomplètes lors de l'évaluation. Un modèle plus grand est la première amélioration à essayer. Lors des essais, il a par exemple ajouté une consigne absente de la fiche consultée (« réduire la vitesse de rotation »). L'interface signale les pages et les nombres absents des extraits, mais pas ce type d'ajout : il faut relire les extraits avant toute intervention.
- **Questions hors document.** Elles sont refusées sous une similarité de 0,60 (`MIN_SIMILARITY`), seuil réglé sur quelques questions de l'article d'exemple.
- **Équations et PDF scannés.** Les équations sont extraites comme du texte brut, et il n'y a pas d'OCR.

## Version précédente

Le [compte rendu PDF](./Compte-rendu-execution-MaintiDoc.pdf) décrit la première version de MaintiDoc, qui cherchait par mots-clés dans le texte.
