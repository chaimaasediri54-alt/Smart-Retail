import json
from collections import Counter

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


# Exact preprocessing used by the Kaggle notebook for validation/inference.
IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

TF_EVAL = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


class BasketGRU(nn.Module):
    """The exact department-level bidirectional GRU architecture from the notebook."""

    def __init__(self, vocab_size=22, emb=32, hid=64):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.gru = nn.GRU(emb, hid, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(hid * 4, 1)

    def forward(self, x, lens):
        e = self.drop(self.emb(x))
        packed = nn.utils.rnn.pack_padded_sequence(
            e, lens.cpu(), batch_first=True, enforce_sorted=False
        )
        out, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(
            out, batch_first=True, total_length=x.shape[1]
        )
        mask = (
            torch.arange(x.shape[1], device=x.device)[None, :] < lens[:, None]
        ).unsqueeze(-1)
        mean = (out * mask).sum(1) / lens[:, None]
        maximum = out.masked_fill(~mask, -1e9).max(1).values
        return self.fc(self.drop(torch.cat([mean, maximum], 1))).squeeze(-1)


def build_label_to_department(classes, rpc2dept):
    """Map CNN class labels (0..199) to department IDs, matching the notebook."""
    return np.array([
        rpc2dept[classes["id2super"][str(class_id + 1)]]
        for class_id in range(200)
    ], dtype=np.int64)


def basket_features(declared, predicted, confidences):
    """Feature construction matching notebook cell 30."""
    if not predicted or not confidences:
        raise ValueError("At least one product crop is required.")

    declared_counts = Counter(declared)
    predicted_counts = Counter(predicted)

    unmatched_total = sum((declared_counts - predicted_counts).values())
    unmatched_total += sum((predicted_counts - declared_counts).values())

    remaining = Counter(declared)
    unmatched_confidences = []
    for pred, conf in zip(predicted, confidences):
        if remaining[pred] > 0:
            remaining[pred] -= 1
        else:
            unmatched_confidences.append(conf)

    return {
        "n_unm_total": int(unmatched_total),
        "abs_count_diff": abs(len(declared) - len(predicted)),
        "n_items": len(predicted),
        "mean_conf": float(np.mean(confidences)),
        "min_conf": float(np.min(confidences)),
        "n_lowconf": int(sum(c < 0.5 for c in confidences)),
        "unm_obs_maxconf": max(unmatched_confidences) if unmatched_confidences else 0.0,
        "unm_obs_meanconf": (
            float(np.mean(unmatched_confidences)) if unmatched_confidences else 0.0
        ),
    }


class CheckoutSystem:
    def __init__(self, project_dir="."):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        with open(f"{project_dir}/classes.json", encoding="utf-8") as f:
            self.classes = json.load(f)
        with open(f"{project_dir}/rpc2dept.json", encoding="utf-8") as f:
            rpc2dept = json.load(f)

        self.id2name = {
            int(k): v for k, v in self.classes["id2name"].items()
        }
        label2dept = build_label_to_department(self.classes, rpc2dept)

        # CNN: ResNet18 with the 200-class head used in the notebook.
        self.vision = models.resnet18(weights=None)
        self.vision.fc = nn.Linear(self.vision.fc.in_features, 200)
        cnn_state = torch.load(
            f"{project_dir}/cnn_resnet18_ft.pt",
            map_location=self.device,
            weights_only=True,
        )
        self.vision.load_state_dict(cnn_state)
        self.vision.to(self.device).eval()

        # GRU: department-level model, exact dimensions from the notebook.
        self.sequence = BasketGRU(22, emb=32, hid=64).to(self.device)
        rnn_state = torch.load(
            f"{project_dir}/rnn_dept.pt",
            map_location=self.device,
            weights_only=True,
        )
        self.sequence.load_state_dict(rnn_state)
        self.sequence.eval()
        self.label2dept = label2dept

        # Logistic regression: saved pipeline, threshold and exact feature list.
        bundle = joblib.load(f"{project_dir}/logreg_final_v3.joblib")
        self.clf = bundle["clf"]
        self.threshold = float(bundle["thr"])
        self.features = list(bundle["feats"])

    @torch.inference_mode()
    def predict_crops(self, images):
        """Classify product crops and return the Top-5 predictions for each image."""
        if not images:
            raise ValueError("Upload at least one product crop.")

        batch = torch.stack([
            TF_EVAL(img.convert("RGB")) for img in images
        ]).to(self.device)

        probabilities = self.vision(batch).float().softmax(1)
        confidences, predicted = probabilities.max(1)
        top_probs, top_indices = torch.topk(probabilities, k=5, dim=1)

        predicted = predicted.cpu().tolist()
        confidences = confidences.cpu().tolist()

        top5_predictions = []
        for probs, indices in zip(top_probs.cpu(), top_indices.cpu()):
            image_predictions = []
            for prob, index in zip(probs.tolist(), indices.tolist()):
                image_predictions.append({
                    "name": self.id2name[index + 1],
                    "confidence": float(prob),
                })
            top5_predictions.append(image_predictions)

        return predicted, confidences, top5_predictions

    @torch.inference_mode()
    def sequence_score(self, declared):
        """Score the declared class sequence after mapping classes to departments."""
        if not declared:
            raise ValueError("Select at least one declared product.")

        dept_sequence = self.label2dept[np.asarray(declared[:30], dtype=np.int64)]
        x = torch.zeros((1, 30), dtype=torch.long, device=self.device)
        x[0, :len(dept_sequence)] = torch.as_tensor(
            dept_sequence, dtype=torch.long, device=self.device
        )
        length = torch.tensor([max(len(dept_sequence), 1)], dtype=torch.long)
        logit = self.sequence(x, length)
        return float(torch.sigmoid(logit).item())

    def process(self, declared, images):
        """Run CNN -> GRU -> Logistic Regression on product crops and declared labels."""
        if not declared or not images:
            raise ValueError("Provide declared products and at least one product crop.")

        predicted, confidences, top5_predictions = self.predict_crops(images)
        rnn_score = self.sequence_score(declared)

        f = basket_features(declared, predicted, confidences)
        f["rnn_decl"] = rnn_score

        row = pd.DataFrame([{name: f[name] for name in self.features}])
        probability = float(self.clf.predict_proba(row)[0, 1])
        call_security = probability > self.threshold

        declared_counts = Counter(declared)
        predicted_counts = Counter(predicted)

        return {
            "decision": "CALL_SECURITY" if call_security else "PAYMENT_OK",
            "p_anomaly": probability,
            "threshold": self.threshold,
            "predicted_labels": predicted,
            "confidences": confidences,
            "top5_predictions": top5_predictions,
            "predicted_names": [self.id2name[p + 1] for p in predicted],
            "declared_names": [self.id2name[c + 1] for c in declared],
            "declared_not_seen": [
                self.id2name[c + 1]
                for c in (declared_counts - predicted_counts).elements()
            ],
            "seen_not_declared": [
                self.id2name[c + 1]
                for c in (predicted_counts - declared_counts).elements()
            ],
            "agents": {
                "vision": {
                    "n_items": len(predicted),
                    "mean_conf": f["mean_conf"],
                    "min_conf": f["min_conf"],
                },
                "sequence": {"rnn_score": rnn_score},
                "decision": {
                    "n_unm_total": f["n_unm_total"],
                    "abs_count_diff": f["abs_count_diff"],
                },
            },
        }
