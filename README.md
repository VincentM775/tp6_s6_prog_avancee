# TP6 - Introduction a l'IA : Prediction des retards de livraison

## Description

Projet Java implementant un pipeline Machine Learning complet avec la librairie **Tribuo** (Oracle Labs).
L'objectif est de predire si une livraison sera en retard a partir de caracteristiques d'une course
(heure de depart, distance, pluie, jour de la semaine, type de vehicule).

Un second modele predit la **pluie** a partir du jour de la semaine et du statut de retard.

## Technologies

| Technologie | Version | Role |
|-------------|---------|------|
| Java | 17+ | Langage |
| Maven | 3.x | Build et dependances |
| Tribuo | 4.3.2 | Framework ML (Oracle Labs) |
| JUnit 5 | 5.10.2 | Tests unitaires |
| Mockito | 5.14.2 | Mocks |

## Structure du projet

```
tp6/
├── pom.xml
├── README.md
└── src/
    ├── main/
    │   ├── java/.../jeuQuizz/
    │   │   ├── App.java                      # Point d'entree - pipeline complet
    │   │   └── HeureDepartPreprocessor.java   # Pretraitement du CSV
    │   └── resources/
    │       └── livraison_retards_dataset.csv  # Dataset original (50 courses)
    └── test/java/.../jeuQuizz/
        ├── AppTest.java                       # Test basique
        ├── LogistiqueLMIATests.java           # Tests prediction retard (7 tests)
        └── PluiePredictionTests.java          # Tests prediction pluie (8 tests)
```

## Dataset

Le fichier `livraison_retards_dataset.csv` contient 50 courses de livraison avec les colonnes :

| Colonne | Type | Description |
|---------|------|-------------|
| `id_course` | int | Identifiant unique |
| `heure_depart` | HH:mm | Heure de depart |
| `distance_km` | double | Distance en kilometres |
| `pluie` | oui/non | Presence de pluie |
| `jour_semaine` | texte | Jour de la semaine |
| `vehicule_type` | texte | Type de vehicule (camion, camionnette, scooter) |
| `retard` | oui/non | Livraison en retard (label a predire) |

## Pipeline ML

### 1. Pretraitement (`HeureDepartPreprocessor`)

- Convertit `heure_depart` (HH:mm) en valeur decimale `heure_decimal` (ex: "08:30" -> 8.5)
- Supprime les colonnes `id_course` et `heure_depart`
- Genere un CSV nettoye pret pour Tribuo

### 2. Configuration des features

| Feature | Processeur | Type |
|---------|-----------|------|
| `heure_decimal` | `DoubleFieldProcessor` | Numerique |
| `distance_km` | `DoubleFieldProcessor` | Numerique |
| `pluie` | `IdentityProcessor` | Categorielle |
| `jour_semaine` | `IdentityProcessor` | Categorielle |
| `vehicule_type` | `IdentityProcessor` | Categorielle |

Label cible : `retard` (oui/non)

### 3. Entrainement

- Algorithme : **Regression Logistique** (`LogisticRegressionTrainer`)
- Split : 80% train / 20% test (seed = 42)

### 4. Resultats

#### Modele 1 - Prediction du retard

| Metrique | Valeur |
|----------|--------|
| Accuracy | 0.90 |
| F1-score (macro) | 0.89 |

Matrice de confusion :
```
       OUI  NON
OUI      6    1
NON      0    3
```

Exemple de prediction :
- Entree : distance=120km, heure=8h, pluie=non, mercredi, camionnette
- Resultat : **OUI** (retard) avec score 0.9999

#### Modele 2 - Prediction de la pluie

| Metrique | Valeur |
|----------|--------|
| Accuracy | 1.00 |
| F1-score (macro) | 1.00 |

Matrice de confusion :
```
       OUI  NON
OUI      7    0
NON      0    3
```

Exemple de prediction :
- Entree : jour=vendredi, retard=oui
- Resultat : **OUI** (pluie) avec score 0.994

## Lancement

### Executer le programme principal

Depuis IntelliJ : Run `App.java` (bouton Play)

Depuis le terminal :
```bash
mvn compile exec:java -Dexec.mainClass="org.univ_paris8.iut.montreuil.qdev.tp2025.gr22.jeuQuizz.App"
```

### Lancer tous les tests (16 tests)

```bash
mvn test
```

### Lancer un test specifique

```bash
# Tests prediction retard (7 tests)
mvn test -Dtest=LogistiqueLMIATests

# Tests prediction pluie (8 tests)
mvn test -Dtest=PluiePredictionTests
```

## Detail des tests

### LogistiqueLMIATests (7 tests ordonnes)

| Ordre | Methode | Description |
|-------|---------|-------------|
| 1 | `prepareDatasets()` | Pretraitement du CSV |
| 2 | `loadDatasets()` | Chargement via `CSVDataSource` |
| 3 | `splitTrainTest()` | Division 80/20 (seed=42) |
| 4 | `training()` | Entrainement regression logistique |
| 5 | `evaluator()` | Evaluation : accuracy, confusion matrix, F1 |
| 6 | `saveModel()` | Serialisation du modele (.ser) |
| 7 | `predictor()` | Chargement du modele et prediction |

### PluiePredictionTests (8 tests ordonnes)

| Ordre | Methode | Description |
|-------|---------|-------------|
| 1 | `prepareDatasets()` | Pretraitement du CSV |
| 2 | `loadDatasets()` | Chargement (label=pluie, features=jour_semaine+retard) |
| 3 | `splitTrainTest()` | Division 80/20 (seed=42) |
| 4 | `training()` | Entrainement regression logistique |
| 5 | `evaluator()` | Evaluation : accuracy, confusion matrix, F1 |
| 6 | `probabilityTree()` | Arbre de probabilites pour chaque prediction |
| 7 | `saveModel()` | Serialisation du modele (.ser) |
| 8 | `predictor()` | Prediction : vendredi + retard=oui |
