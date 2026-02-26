package org.univ_paris8.iut.montreuil.qdev.tp2025.gr22.jeuQuizz;

import org.tribuo.*;
import org.tribuo.impl.ArrayExample;
import org.tribuo.classification.*;
import org.tribuo.classification.evaluation.*;
import org.tribuo.classification.sgd.linear.LogisticRegressionTrainer;
import org.tribuo.data.csv.CSVDataSource;
import org.tribuo.data.columnar.*;
import org.tribuo.data.columnar.processors.field.*;
import org.tribuo.data.columnar.processors.response.*;
import org.tribuo.evaluation.TrainTestSplitter;

import java.io.IOException;
import java.nio.file.*;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;

public class App {

    public static void main(String[] args) throws IOException {
        Path input = Paths.get("src", "main", "resources", "livraison_retards_dataset.csv");
        Path output = Paths.get("src", "main", "resources", "livraison_retards_dataset_converted.csv");

        // 1. Prétraitement
        System.out.println("=== 1. Prétraitement ===");
        HeureDepartPreprocessor.convertPreprocessor(input, output);
        System.out.println("Fichier converti créé : " + output);

        // 2. Configuration des features
        LabelFactory labelFactory = new LabelFactory();
        LinkedHashMap<String, FieldProcessor> fieldProcessors = new LinkedHashMap<>();
        fieldProcessors.put("heure_decimal", new DoubleFieldProcessor("heure_decimal"));
        fieldProcessors.put("distance_km", new DoubleFieldProcessor("distance_km"));
        fieldProcessors.put("pluie", new IdentityProcessor("pluie"));
        fieldProcessors.put("jour_semaine", new IdentityProcessor("jour_semaine"));
        fieldProcessors.put("vehicule_type", new IdentityProcessor("vehicule_type"));

        FieldResponseProcessor<Label> responseProcessor =
                new FieldResponseProcessor<>("retard", "non", labelFactory);
        RowProcessor<Label> rowProcessor = new RowProcessor<>(responseProcessor, fieldProcessors);

        // 3. Chargement et split
        System.out.println("\n=== 2. Chargement des données ===");
        CSVDataSource<Label> dataSource = new CSVDataSource<>(output, rowProcessor, true);
        TrainTestSplitter<Label> splitter = new TrainTestSplitter<>(dataSource, 0.8, 42L);
        MutableDataset<Label> train = new MutableDataset<>(splitter.getTrain());
        MutableDataset<Label> test = new MutableDataset<>(splitter.getTest());
        System.out.println("Train: " + train.size() + " exemples");
        System.out.println("Test: " + test.size() + " exemples");

        // 4. Entraînement
        System.out.println("\n=== 3. Entraînement (Régression Logistique) ===");
        LogisticRegressionTrainer trainer = new LogisticRegressionTrainer();
        Model<Label> model = trainer.train(train);
        System.out.println("Modèle entraîné !");

        // 5. Évaluation
        System.out.println("\n=== 4. Évaluation ===");
        LabelEvaluator evaluator = new LabelEvaluator();
        LabelEvaluation evaluation = evaluator.evaluate(model, test);
        System.out.println("Accuracy: " + evaluation.accuracy());
        System.out.println("F1-score (macro): " + evaluation.macroAveragedF1());
        System.out.println("Matrice de confusion:\n" + evaluation.getConfusionMatrix());

        // 6. Prédiction
        System.out.println("=== 5. Prédiction ===");
        System.out.println("Entrée: distance=120km, heure=8h, pluie=non, mercredi, camionnette");
        List<Feature> features = new ArrayList<>();
        features.add(new Feature("distance_km@value", 120.0));
        features.add(new Feature("heure_decimal@value", 8.0));
        features.add(new Feature("pluie@non", 1.0));
        features.add(new Feature("jour_semaine@mercredi", 1.0));
        features.add(new Feature("vehicule_type@camionnette", 1.0));
        ArrayExample<Label> example = new ArrayExample<>(new Label("non"), features);
        Prediction<Label> prediction = model.predict(example);
        System.out.println("Résultat: " + prediction.getOutput());
        System.out.println("Scores: " + prediction.getOutputScores());

        // Nettoyage
        Files.deleteIfExists(output);
    }
}
