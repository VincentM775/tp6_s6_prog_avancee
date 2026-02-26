package org.univ_paris8.iut.montreuil.qdev.tp2025.gr22.jeuQuizz;

import org.junit.jupiter.api.*;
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
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.nio.file.*;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

@TestMethodOrder(MethodOrderer.OrderAnnotation.class)
public class LogistiqueLMIATests {

    private static final String fileName = "livraison_retards_dataset.csv";
    private static final String newFileName = "livraison_retards_dataset_converted.csv";
    private static final String modelFile = "livraison_regressor.ser";
    private static final Path input = Paths.get("src", "main", "resources", fileName);
    private static final Path output = Paths.get("src", "main", "resources", newFileName);
    private static final Path MODEL_PATH = Paths.get("src", "main", "resources", modelFile);

    private static LabelFactory labelFactory;
    private static LinkedHashMap<String, FieldProcessor> fieldProcessors;
    private static RowProcessor<Label> rowProcessor;
    private static CSVDataSource<Label> dataSource;
    private static MutableDataset<Label> train;
    private static MutableDataset<Label> test;
    private static Model<Label> model;
    private static Prediction<Label> prediction;

    @BeforeAll
    static void setUp() {
        labelFactory = new LabelFactory();
        fieldProcessors = new LinkedHashMap<>();
        configFile();
    }

    private static void configFile() {
        fieldProcessors.put("heure_decimal", new DoubleFieldProcessor("heure_decimal"));
        fieldProcessors.put("distance_km", new DoubleFieldProcessor("distance_km"));
        fieldProcessors.put("pluie", new IdentityProcessor("pluie"));
        fieldProcessors.put("jour_semaine", new IdentityProcessor("jour_semaine"));
        fieldProcessors.put("vehicule_type", new IdentityProcessor("vehicule_type"));

        FieldResponseProcessor<Label> responseProcessor =
                new FieldResponseProcessor<>("retard", "non", labelFactory);
        rowProcessor = new RowProcessor<>(responseProcessor, fieldProcessors);
    }

    // Test 1 – Préparer les datasets
    @Test
    @Order(1)
    void prepareDatasets() throws IOException {
        HeureDepartPreprocessor.convertPreprocessor(input, output);
        assertTrue(Files.exists(output), "Le fichier converti doit exister");
        assertTrue(Files.size(output) > 0, "Le fichier converti ne doit pas être vide");
    }

    // Test 2 – Charger les datasets
    @Test
    @Order(2)
    void loadDatasets() {
        dataSource = new CSVDataSource<>(output, rowProcessor, true);
        assertNotNull(dataSource, "La source de données ne doit pas être null");
    }

    // Test 3 – Diviser train/test
    @Test
    @Order(3)
    void splitTrainTest() {
        TrainTestSplitter<Label> splitter = new TrainTestSplitter<>(dataSource, 0.8, 42L);
        train = new MutableDataset<>(splitter.getTrain());
        test = new MutableDataset<>(splitter.getTest());
        assertTrue(train.size() > 0, "Le dataset d'entraînement ne doit pas être vide");
        assertTrue(test.size() > 0, "Le dataset de test ne doit pas être vide");
        System.out.println("Train size: " + train.size());
        System.out.println("Test size: " + test.size());
    }

    // Test 4 – Entraîner le modèle
    @Test
    @Order(4)
    void training() {
        LogisticRegressionTrainer trainer = new LogisticRegressionTrainer();
        model = trainer.train(train);
        assertNotNull(model, "Le modèle ne doit pas être null");
    }

    // Test 5 – Évaluer le modèle
    @Test
    @Order(5)
    void evaluator() {
        LabelEvaluator evaluator = new LabelEvaluator();
        LabelEvaluation evaluation = evaluator.evaluate(model, test);
        System.out.println("Accuracy: " + evaluation.accuracy());
        System.out.println("Matrice de confusion:\n" + evaluation.getConfusionMatrix());
        System.out.println("F1-score (macro): " + evaluation.macroAveragedF1());
        assertTrue(evaluation.accuracy() >= 0, "L'accuracy doit être >= 0");
    }

    // Test 6 – Sauvegarder le modèle
    @Test
    @Order(6)
    void saveModel() throws IOException {
        try (ObjectOutputStream oos = new ObjectOutputStream(Files.newOutputStream(MODEL_PATH))) {
            oos.writeObject(model);
        }
        assertTrue(Files.exists(MODEL_PATH), "Le fichier modèle doit exister");
    }

    // Test 7 – Prédiction
    @Test
    @Order(7)
    @SuppressWarnings("unchecked")
    void predictor() throws IOException, ClassNotFoundException {
        Model<Label> loadedModel;
        try (ObjectInputStream ois = new ObjectInputStream(Files.newInputStream(MODEL_PATH))) {
            loadedModel = (Model<Label>) ois.readObject();
        }

        List<Feature> features = new ArrayList<>();
        features.add(new Feature("distance_km@value", 120.0));
        features.add(new Feature("heure_decimal@value", 8.0));
        features.add(new Feature("pluie@non", 1.0));
        features.add(new Feature("jour_semaine@mercredi", 1.0));
        features.add(new Feature("vehicule_type@camionnette", 1.0));

        ArrayExample<Label> example = new ArrayExample<>(new Label("non"), features);
        prediction = loadedModel.predict(example);

        assertNotNull(prediction, "La prédiction ne doit pas être null");
        System.out.println("Prédiction: " + prediction.getOutput());
        System.out.println("Scores: " + prediction.getOutputScores());
    }

    @AfterAll
    static void tearDown() throws IOException {
        Files.deleteIfExists(output);
        Files.deleteIfExists(MODEL_PATH);
    }
}
