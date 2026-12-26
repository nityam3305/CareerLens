import json
from collections import Counter

from datasets import load_dataset
from huggingface_hub import HfApi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import make_pipeline

from prepare_data import ROLES, make_input


DATASET_NAME = "sukhrobnurali/resume-parsing-vision"

# Record the exact dataset version so we can reproduce this experiment.
revision = "3c254be39d45f69c6e20bfb325b4e6ccb3b5e393"
print("Dataset revision:", revision)

# Load only the splits we need for this experiment.
dataset = load_dataset(DATASET_NAME, revision=revision)


def prepare_split(split_name):
    """Return model inputs and labels for the six selected roles."""
    split = dataset[split_name].select_columns(
        ["desired_position", "ground_truth"]
    )

    texts = []
    labels = []

    for row in split:
        label = row["desired_position"]

        if label not in ROLES:
            continue

        profile = json.loads(row["ground_truth"])
        text = make_input(profile)

        if text:
            texts.append(text)
            labels.append(label)

    return texts, labels


# Training data is for learning; validation data is for checking.
X_train, y_train = prepare_split("train")
X_val, y_val = prepare_split("validation")

print("\nTraining examples:", len(X_train))
print("Training examples per role:", dict(Counter(y_train)))

print("\nValidation examples:", len(X_val))
print("Validation examples per role:", dict(Counter(y_val)))

# Build the same kind of pipeline you tried in the small example.
model = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), min_df=2),
    LogisticRegression(max_iter=2000, random_state=42),
)

# Train the vectorizer and classifier using training data only.
model.fit(X_train, y_train)

# Ask the trained model to predict the validation labels.
predictions = model.predict(X_val)

print("\n--- VALIDATION RESULTS ---")
print("Accuracy:", round(accuracy_score(y_val, predictions), 3))
print(
    "Macro F1:",
    round(f1_score(y_val, predictions, average="macro", zero_division=0), 3),
)

print("\nPer-role results:")
print(
    classification_report(
        y_val,
        predictions,
        labels=ROLES,
        zero_division=0,
    )
)

print("\n--- STRONGEST FEATURES FOR EACH ROLE ---")

vectorizer = model.named_steps["tfidfvectorizer"]
classifier = model.named_steps["logisticregression"]

feature_names = vectorizer.get_feature_names_out()

for role, weights in zip(classifier.classes_, classifier.coef_):
    # Get the indexes of the ten largest weights.
    top_indexes = weights.argsort()[-10:][::-1]

    print(f"\n{role}:")
    for index in top_indexes:
        print(f"  {feature_names[index]}: {weights[index]:.3f}")
        
from sklearn.metrics.pairwise import cosine_similarity

# Compare the prepared validation texts with the training texts.
# Use the vocabulary already learned from the training data.
train_vectors = vectorizer.transform(X_train)
val_vectors = vectorizer.transform(X_val)

similarities = cosine_similarity(val_vectors, train_vectors)

# For every validation example, find its closest training example.
closest_scores = similarities.max(axis=1)

exact_matches = sum(
    val_text.lower() == train_text.lower()
    for val_text in X_val
    for train_text in X_train
)

print("\n--- TRAIN / VALIDATION SIMILARITY CHECK ---")
print("Exact matching text pairs:", exact_matches)
print("Highest similarity:", round(float(closest_scores.max()), 3))
print("Average closest similarity:", round(float(closest_scores.mean()), 3))
print(
    "Validation examples with similarity >= 0.80:",
    int((closest_scores >= 0.80).sum()),
)

from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
import matplotlib.pyplot as plt

# Prepare the held-out test examples.
X_test, y_test = prepare_split("test")

# Stop if an exact prepared text appears in more than one split.
development_texts = {text.lower() for text in X_train + X_val}
test_overlaps = sum(
    text.lower() in development_texts for text in X_test
)

print("\nExact test overlaps with train or validation:", test_overlaps)

if test_overlaps:
    raise ValueError("Test overlap found. Investigate before evaluating.")

# Make predictions using the model trained earlier.
test_predictions = model.predict(X_test)

print("\n--- HELD-OUT TEST RESULTS ---")
print("Test examples:", len(X_test))
print("Test examples per role:", dict(Counter(y_test)))
print("Accuracy:", round(accuracy_score(y_test, test_predictions), 3))
print(
    "Macro F1:",
    round(
        f1_score(
            y_test,
            test_predictions,
            labels=ROLES,
            average="macro",
            zero_division=0,
        ),
        3,
    ),
)

print("\nPer-role results:")
print(
    classification_report(
        y_test,
        test_predictions,
        labels=ROLES,
        zero_division=0,
    )
)

# Save a confusion matrix so we can inspect mistakes visually.
matrix = confusion_matrix(y_test, test_predictions, labels=ROLES)

display = ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=ROLES,
)
display.plot(xticks_rotation=45, colorbar=False)

plt.title("CareerLens: Held-out Test Results")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.close()

print("Saved confusion_matrix.png")