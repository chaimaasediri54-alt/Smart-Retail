
import os
import glob
import torch
import pandas as pd

from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from models import CheckoutSystem


# 1. Charger le modèle CNN
print("Chargement du modele CNN...")
system = CheckoutSystem()

# 2. Trouver les images
IMAGE_DIR = "validation_crops"
image_paths = sorted(glob.glob(os.path.join(IMAGE_DIR, "*.jpg")))

if not image_paths:
    raise FileNotFoundError("Aucune image JPG trouvee dans sample_crops")

print("Nombre d'images :", len(image_paths))


# 3. Tester les images par lots
results = []
batch_size = 8

for start in range(0, len(image_paths), batch_size):

    batch_paths = image_paths[start:start + batch_size]
    images = []
    expected_names = []

    for path in batch_paths:
        # Nom : category_id_category_name_annotation_id.jpg
        parts = os.path.splitext(os.path.basename(path))[0].split("_")

        expected_name = "_".join(parts[1:-1])
        expected_names.append(expected_name)

        image = Image.open(path).convert("RGB")
        images.append(image)

    # Prediction CNN
    output = system.predict_crops(images)

    predicted_indices = output[0]
    confidences = output[1]

    for i, path in enumerate(batch_paths):

        predicted_index = int(predicted_indices[i])
        predicted_name = system.id2name[predicted_index + 1]
        confidence = float(confidences[i])

        expected_name = expected_names[i]

        results.append({
            "Image": os.path.basename(path),
            "Real_Product": expected_name,
            "Predicted_Product": predicted_name,
            "Confidence": confidence,
            "Correct": expected_name == predicted_name
        })

    print(f"Images testees : {min(start + batch_size, len(image_paths))}/{len(image_paths)}")


# 4. Evaluation
df = pd.DataFrame(results)

accuracy = accuracy_score(
    df["Real_Product"],
    df["Predicted_Product"]
)

correct = int(df["Correct"].sum())
incorrect = len(df) - correct

print("\n========== RESULTATS CNN ==========")
print("Total images :", len(df))
print("Correct predictions :", correct)
print("Incorrect predictions :", incorrect)
print("Accuracy :", round(accuracy * 100, 2), "%")

print("\n========== CLASSIFICATION REPORT ==========")
print(classification_report(
    df["Real_Product"],
    df["Predicted_Product"],
    zero_division=0
))

# 5. Sauvegarder les resultats
df.to_csv("cnn_test_results.csv", index=False)

print("\nResultats sauvegardes dans cnn_test_results.csv")

print("\nPremiers resultats :")
print(df.head(10).to_string(index=False))
