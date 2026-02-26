package org.univ_paris8.iut.montreuil.qdev.tp2025.gr22.jeuQuizz;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;

public class HeureDepartPreprocessor {

    public static void convertPreprocessor(Path input, Path output) throws IOException {
        try (BufferedReader reader = Files.newBufferedReader(input);
             BufferedWriter writer = Files.newBufferedWriter(output)) {

            // Écrire le header du fichier de sortie
            writer.write("heure_decimal,distance_km,pluie,jour_semaine,vehicule_type,retard");
            writer.newLine();

            // Lire et ignorer le header d'entrée
            String header = reader.readLine();

            String line;
            while ((line = reader.readLine()) != null) {
                if (line.isBlank()) continue;

                String[] fields = line.split(",");
                // Colonnes: id_course(0), heure_depart(1), distance_km(2), pluie(3), jour_semaine(4), vehicule_type(5), retard(6)

                String heureDepart = fields[1].trim();
                String[] heureParts = heureDepart.split(":");
                int heures = Integer.parseInt(heureParts[0]);
                int minutes = Integer.parseInt(heureParts[1]);
                double heureDecimal = heures + minutes / 60.0;

                writer.write(String.format(Locale.US, "%.1f,%s,%s,%s,%s,%s",
                        heureDecimal,
                        fields[2].trim(),  // distance_km
                        fields[3].trim(),  // pluie
                        fields[4].trim(),  // jour_semaine
                        fields[5].trim(),  // vehicule_type
                        fields[6].trim()   // retard
                ));
                writer.newLine();
            }
        }
    }
}
