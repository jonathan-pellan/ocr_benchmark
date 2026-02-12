# Benchmarking de solutions de parsing documentaire

Ce projet concerne un benchmarking de parsing documentaires de plusieurs outils :

* API Mistral OCR 3
* VLM LightOnOCR-2-1B
* Docling
* Marker

Ce projet inclut :

* Un ensemble de scripts dans le dossier `scripts` se distinguent en 2 catégories :
    * Les fichiers `run_ocr.py`, `io.py`, `schema.py`, `loaders.py`, `init_gt_from_mistral`, ainsi que tous les connecteurs dans le dossier `scripts/adapters/` concernent la partie génération OCR des différents outils à partir des fichiers PDF insérés dans le dossier `data/raw/`. Pour les outils Docling, Marker, l'installation des librairies correspondantes et présentes dans les dépendances du projet est nécessaire. Pour LightOnOCR, il est nécessaire d'exécuter le modèle via vLLM pour faire fonctionner le connecteur qui exploite l'API OpenAI-compatible disponible lors du lancement du serveur.

    ```sh
    vllm serve ...
    ```

    Pour générer l'OCR avec le modèle ou pipeline, on utilise ensuite la commande suivante, en choisissant l'une des options pour le connecteur (paramètre `--adapter`) :

    ```sh
    python -m scripts.run_ocr --adapter [mistral|docling|lightonocr|marker]
    ```

    Le script devrait générer un fichier JSON dans le dossier `outputs/ocr/<nom de l'outil>` correspondant pour chaque fichier PDF présent dans le répertoire `data/raw/`. 

    * Les fichiers `aggregate.py`, `evaluate.py`, `metrics.py` et `parse_md.py` font parties de la partie évaluation du benchmark. En pratique, les 4 premiers fichiers sont liés entre eux et l'exécution du benchmark se fait via la fonction `main.py` :

    ```sh
    python -m main --gt-dir data/gt --pred-dir outputs/ocr --output-dir outputs/benchmark
    ```
    Le script nécessite que des fichiers ait été générés au préalable avec la partie génération OCR. Le script génère plusieurs fichiers résumant les métriques évaluées (CER/WER, Recall, Precision, F1-score, TEDS, et NED pour les formules) sous forme de fichiers CSV (`scores_by_document.csv`, `scores_global.csv`) et d'un fichier résumant les résultats au format JSON `results_full.json`.

    * Le fichier `time_metrics.py` utilise les mesures temporelles effectuées lors de la génération OCR pour créer un tableau récapitulatif avec des moyennes, médianes et temps total pour la génération de chaque solution OCR.

    ```sh
    python -m scripts.time_metrics --pred-dir outputs/ocr --output-dir outputs/benchmark
    ```

    Les résultats sont compilés dans le dossier `outputs/benchmark\` comme pour les autres métriques. En pratique, ce script génère 4 fichiers : `time_by_document.csv`, `time_by_page.csv` et `time_by_tool.csv` ainsi qu'un fichier résumant ces résultats au format JSON `time_summary.json`.