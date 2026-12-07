from __future__ import annotations

import csv
import html
import io
import json
import math
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from datetime import datetime

from flask import Flask, jsonify, render_template, request, send_file

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)
SOURCE_CSV = BASE_DIR / "spam.csv"
FEEDBACK_CSV = DATA_DIR / "feedback.csv"
MODEL_PATH = MODEL_DIR / "spam_model.json"

app = Flask(__name__, template_folder=str(BASE_DIR / "templates"), static_folder=str(BASE_DIR / "static"))
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.I)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
NUMBER_RE = re.compile(r"\b\d{5,}\b")
PUNCT_RE = re.compile(r"[^\w\s]|_", re.UNICODE)


def clean_text(text: str) -> str:
    text = html.unescape(unicodedata.normalize("NFC", str(text)))
    text = text.lower()
    text = EMAIL_RE.sub(" emailtoken ", text)
    text = URL_RE.sub(" urltoken ", text)
    text = NUMBER_RE.sub(" longnumtoken ", text)
    text = PUNCT_RE.sub(" ", text)
    return " ".join(text.split())


def load_source() -> list[dict]:
    raw = BASE_DIR / "spam.csv"
    rows = []
    if not raw.exists():
        return rows

    with raw.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        if "v1" in fieldnames and "v2" in fieldnames:
            for r in reader:
                label = str(r.get("v1", "")).lower().strip()
                text = str(r.get("v2", "")).strip()
                if label in ("spam", "ham") and text:
                    rows.append({"label": label, "text": text})
        elif "label" in fieldnames and "text" in fieldnames:
            for r in reader:
                label = str(r.get("label", "")).lower().strip()
                text = str(r.get("text", "")).strip()
                if label in ("spam", "ham") and text:
                    rows.append({"label": label, "text": text})

    unique = {}
    for row in rows:
        unique[(row["label"], row["text"])] = row
    return list(unique.values())


def save_source(rows: list[dict]):
    unique = {}
    for row in rows:
        label = str(row.get("label", "")).lower().strip()
        text = str(row.get("text", "")).strip()
        if label in ("spam", "ham") and text:
            unique[(label, text)] = {"label": label, "text": text}
    with SOURCE_CSV.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["label", "text"])
        writer.writeheader()
        writer.writerows(unique.values())


def stratified_split(rows: list[dict], test_fraction: float = 0.2):
    rng = random.Random(42)
    groups = {"ham": [], "spam": []}
    for row in rows:
        groups[row["label"]].append(row)
    train, test = [], []
    for label in ("ham", "spam"):
        shuffled = groups[label][:]
        rng.shuffle(shuffled)
        n_test = max(1, int(round(len(shuffled) * test_fraction)))
        test.extend(shuffled[:n_test])
        train.extend(shuffled[n_test:])
    return train, test


def stratified_kfold(rows: list[dict], n_splits: int = 5):
    rng = random.Random(42)
    groups = {"ham": [], "spam": []}
    for index, row in enumerate(rows):
        groups[row["label"]].append(index)

    folds = [[] for _ in range(n_splits)]
    for label in ("ham", "spam"):
        indices = groups[label][:]
        rng.shuffle(indices)
        for position, index in enumerate(indices):
            folds[position % n_splits].append(index)

    for validation_indices in folds:
        validation_set = set(validation_indices)
        train_indices = [index for index in range(len(rows)) if index not in validation_set]
        yield (
            [rows[index] for index in train_indices],
            [rows[index] for index in validation_indices],
        )


class PureSpamModel:
    def __init__(self):
        self.vocab = {}
        self.idf = {}
        self.nb_counts = {"ham": Counter(), "spam": Counter()}
        self.nb_totals = {"ham": 0, "spam": 0}
        self.nb_docs = {"ham": 0, "spam": 0}
        self.train_vectors = []
        self.train_labels = []
        self.binary_training_data = []
        self.binary_word_counts = {"ham": Counter(), "spam": Counter()}

    def fit(self, rows: list[dict]):
        docs = [clean_text(r["text"]) for r in rows]
        df = Counter()
        tokenized = []
        for doc in docs:
            tokens = doc.split()
            tokenized.append(tokens)
            df.update(set(tokens))
        words = sorted(df)
        self.vocab = {word: i for i, word in enumerate(words)}
        n = len(docs)
        self.idf = {word: math.log((n + 1) / (count + 1)) + 1 for word, count in df.items()}

        self.nb_counts = {"ham": Counter(), "spam": Counter()}
        self.nb_totals = {"ham": 0, "spam": 0}
        self.nb_docs = {"ham": 0, "spam": 0}
        self.train_vectors, self.train_labels = [], []
        for row, tokens in zip(rows, tokenized):
            label = row["label"]
            counts = Counter(tokens)
            self.nb_docs[label] += 1
            self.nb_counts[label].update(counts)
            self.nb_totals[label] += sum(counts.values())
            self.train_vectors.append(self.tfidf(tokens))
            self.train_labels.append(label)
            self.binary_training_data.append((set(tokens), label))
            self.binary_word_counts[label].update(set(tokens))

    def tfidf(self, tokens):
        counts = Counter(tokens)
        vector = {}
        norm = 0.0
        for word, count in counts.items():
            if word in self.vocab:
                value = count * self.idf.get(word, 1.0)
                vector[word] = value
                norm += value * value
        norm = math.sqrt(norm)
        if norm:
            vector = {word: value / norm for word, value in vector.items()}
        return vector

    def nb_probability(self, text):
        tokens = clean_text(text).split()
        total_docs = sum(self.nb_docs.values())
        scores = {}
        v = max(1, len(self.vocab))
        for label in ("ham", "spam"):
            prior = (self.nb_docs[label] + 1) / (total_docs + 2)
            score = math.log(prior)
            denominator = self.nb_totals[label] + len(self.vocab)
            for token in set(tokens):
                if token in self.vocab:
                    score += math.log((self.nb_counts[label][token] + 1) / denominator)
            scores[label] = score
        maximum = max(scores.values())
        exps = {label: math.exp(score - maximum) for label, score in scores.items()}
        return exps["spam"] / sum(exps.values())

    def knn_probability(self, text, k=5):
        if not self.train_vectors:
            return 0.5
        query = self.tfidf(clean_text(text).split())
        scored = []
        for vector, label in zip(self.train_vectors, self.train_labels):
            dot = sum(value * vector.get(word, 0.0) for word, value in query.items())
            norm_a = math.sqrt(sum(value * value for value in query.values()))
            norm_b = math.sqrt(sum(value * value for value in vector.values()))
            cosine = dot / (norm_a * norm_b) if norm_a and norm_b else 0.0
            scored.append((cosine, label))
        scored.sort(reverse=True)
        neighbors = scored[:min(k, len(scored))]
        weighted_spam = 0.0
        total_weight = 0.0
        for similarity, label in neighbors:
            weight = 1.0 / (1.0 - similarity + 0.01)
            total_weight += weight
            if label == "spam":
                weighted_spam += weight
        return weighted_spam / total_weight if total_weight else 0.5

    def bernoulli_probability(self, text, alpha=1.0):
        tokens = set(clean_text(text).split())
        total_docs = sum(self.nb_docs.values())
        scores = {}

        for label in ("ham", "spam"):
            label_docs = self.nb_docs[label]
            score = math.log((label_docs + 1) / (total_docs + 2))
            for word in self.vocab:
                present = word in tokens
                word_docs = self.binary_word_counts[label][word]
                probability = (word_docs + alpha) / (label_docs + 2 * alpha)
                score += math.log(probability if present else 1 - probability)
            scores[label] = score

        maximum = max(scores.values())
        exps = {label: math.exp(score - maximum) for label, score in scores.items()}
        return exps["spam"] / sum(exps.values())

    def predict(self, text):
        mnb_score = self.nb_probability(text)
        bnb_score = self.bernoulli_probability(text)
        knn_score = self.knn_probability(text)
        return {
            "multinomial_nb": mnb_score,
            "bernoulli_nb": bnb_score,
            "knn": knn_score,
        }


def predict_metrics(model, test_rows):
    actual, predicted = [], []
    for row in test_rows:
        label, _, _, _ = model.predict(row["text"])
        actual.append(row["label"])
        predicted.append(label)
    return evaluate(actual, predicted)


def evaluate(actual, predicted):
    labels = ("ham", "spam")
    cm = [[0, 0], [0, 0]]
    for truth, pred in zip(actual, predicted):
        cm[labels.index(truth)][labels.index(pred)] += 1
    tn, fp = cm[0]
    fn, tp = cm[1]
    accuracy = (tp + tn) / max(1, tp + tn + fp + fn)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    return {"accuracy": round(accuracy, 4), "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4), "confusion_matrix": cm}


def train_models(rows: list[dict], test_fraction: float = 0.2):
    train, test = stratified_split(rows, test_fraction)

    cv_metrics = {"multinomial_nb": [], "bernoulli_nb": [], "knn": []}
    for train_fold, validation_fold in stratified_kfold(train, n_splits=5):
        fold_model = PureSpamModel()
        fold_model.fit(train_fold)

        actual = []
        pred_by_model = {name: [] for name in cv_metrics}
        for row in validation_fold:
            scores = fold_model.predict(row["text"])
            actual.append(row["label"])
            for name, score in scores.items():
                pred_by_model[name].append("spam" if score >= 0.5 else "ham")

        for name in cv_metrics:
            cv_metrics[name].append(evaluate(actual, pred_by_model[name]))

    cv_summary = {}
    for name, fold_results in cv_metrics.items():
        mean_f1 = sum(r["f1"] for r in fold_results) / len(fold_results)
        cv_summary[name] = {
            "cv_f1_mean": round(mean_f1, 4),
            "cv_f1_std": round((sum((r["f1"] - mean_f1) ** 2 for r in fold_results) / len(fold_results)) ** 0.5, 4),
            "cv_accuracy": round(sum(r["accuracy"] for r in fold_results) / len(fold_results), 4),
            "cv_precision": round(sum(r["precision"] for r in fold_results) / len(fold_results), 4),
            "cv_recall": round(sum(r["recall"] for r in fold_results) / len(fold_results), 4),
        }

    final_name = max(cv_summary, key=lambda name: cv_summary[name]["cv_f1_mean"])

    model = PureSpamModel()
    model.fit(train)

    actual = []
    pred_by_model = {name: [] for name in cv_metrics}
    for row in test:
        scores = model.predict(row["text"])
        actual.append(row["label"])
        for name, score in scores.items():
            pred_by_model[name].append("spam" if score >= 0.5 else "ham")

    metrics = {name: evaluate(actual, pred_by_model[name]) for name in cv_metrics}
    for name, metric in metrics.items():
        metric.update(cv_summary[name])
        metric.update({"train_size": len(train), "test_size": len(test)})

    model_state = dict(model.__dict__)
    model_state.pop("binary_training_data", None)

    artifacts = {
        "model": model_state,
        "metrics": metrics,
        "final_name": final_name,
        "cv_summary": cv_summary,
        "trained_at": datetime.now().isoformat(),
        "train_rows": len(train),
    }
    MODEL_PATH.write_text(json.dumps(artifacts, ensure_ascii=False), encoding="utf-8")
    return model, artifacts


def ensure_model():
    if not MODEL_PATH.exists():
        return train_models(load_source())
    data = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    model = PureSpamModel()
    model.vocab = data["model"].get("vocab", {})
    model.idf = data["model"].get("idf", {})
    model.nb_counts = {key: Counter(value) for key, value in data["model"].get("nb_counts", {}).items()}
    model.nb_totals = data["model"].get("nb_totals", {})
    model.nb_docs = data["model"].get("nb_docs", {})
    model.train_vectors = data["model"].get("train_vectors", [])
    model.train_labels = data["model"].get("train_labels", [])
    model.binary_word_counts = {key: Counter(value) for key, value in data["model"].get("binary_word_counts", {}).items()}
    model.binary_training_data = data["model"].get("binary_training_data", [])
    return model, data


@app.context_processor
def inject_globals():
    return {"year": datetime.now().year}


@app.route("/")
def index():
    rows = load_source()
    counts = Counter(row["label"] for row in rows)
    return render_template("index.html", total=len(rows), ham=counts["ham"], spam=counts["spam"])


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text", "")).strip()
    if not text:
        return jsonify({"ok": False, "error": "Vui lòng nhập nội dung tin nhắn."}), 400

    model, artifacts = ensure_model()
    scores = model.predict(text)
    final_name = artifacts.get("final_name", "multinomial_nb")
    final_score = scores.get(final_name, scores["multinomial_nb"])
    final_label = "spam" if final_score >= 0.5 else "ham"

    return jsonify({
        "ok": True,
        "label": final_label,
        "confidence": round(max(final_score, 1 - final_score) * 100, 2),
        "spam_probability": round(final_score * 100, 2),
        "final_name": final_name,
        "models": {
            "multinomial_nb": {"label": "spam" if scores["multinomial_nb"] >= 0.5 else "ham", "spam_probability": round(scores["multinomial_nb"] * 100, 2)},
            "bernoulli_nb": {"label": "spam" if scores["bernoulli_nb"] >= 0.5 else "ham", "spam_probability": round(scores["bernoulli_nb"] * 100, 2)},
            "knn": {"label": "spam" if scores["knn"] >= 0.5 else "ham", "spam_probability": round(scores["knn"] * 100, 2)},
        },
        "cleaned_text": clean_text(text),
    })


@app.route("/api/train", methods=["POST"])
def api_train():
    try:
        payload = request.get_json(silent=True) or {}
        test_size = min(max(float(payload.get("test_size", 0.2)), 0.1), 0.4)
        _, artifacts = train_models(load_source(), test_size)
        return jsonify({"ok": True, "metrics": artifacts["metrics"]})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


@app.route("/api/metrics")
def api_metrics():
    rows = load_source()
    counts = Counter(row["label"] for row in rows)
    _, artifacts = ensure_model()
    return jsonify({
        "total": len(rows),
        "ham": counts["ham"],
        "spam": counts["spam"],
        "metrics": artifacts["metrics"],
        "cv_summary": artifacts.get("cv_summary", {}),
        "final_name": artifacts.get("final_name"),
        "trained_at": artifacts.get("trained_at"),
    })


@app.route("/api/feedback", methods=["POST"])
def api_feedback():
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text", "")).strip()
    label = str(payload.get("label", "")).strip().lower()
    predicted = str(payload.get("predicted", ""))
    if not text or label not in ("spam", "ham"):
        return jsonify({"ok": False, "error": "Dữ liệu phản hồi không hợp lệ."}), 400
    exists = FEEDBACK_CSV.exists()
    with FEEDBACK_CSV.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "label", "predicted", "created_at"])
        if not exists:
            writer.writeheader()
        writer.writerow({"text": text, "label": label, "predicted": predicted, "created_at": datetime.now().isoformat()})
    return jsonify({"ok": True, "message": "Đã ghi nhận phản hồi."})


@app.route("/api/upload", methods=["POST"])
def api_upload():
    file = request.files.get("file")
    if not file:
        return jsonify({"ok": False, "error": "Chưa chọn tệp dữ liệu."}), 400
    name = file.filename.lower()
    if not (name.endswith(".csv") or name.endswith(".txt")):
        return jsonify({"ok": False, "error": "Chỉ hỗ trợ CSV hoặc TXT."}), 400
    try:
        content = file.read().decode("utf-8-sig")
        rows = []
        if name.endswith(".csv"):
            reader = csv.DictReader(io.StringIO(content))
            if reader.fieldnames and "label" in reader.fieldnames and "text" in reader.fieldnames:
                rows = list(reader)
            else:
                return jsonify({"ok": False, "error": "Cần có cột label và text."}), 400
        else:
            for line in content.splitlines():
                parts = line.split("\t", 1)
                if len(parts) == 2:
                    rows.append({"label": parts[0], "text": parts[1]})

        normalized = []
        for row in rows:
            label = str(row.get("label", "")).lower().strip()
            text = str(row.get("text", "")).strip()
            if label in ("spam", "ham") and text:
                normalized.append({"label": label, "text": text})
        if len(normalized) < 20:
            return jsonify({"ok": False, "error": "Dữ liệu cần ít nhất 20 dòng hợp lệ."}), 400
        save_source(normalized)
        _, artifacts = train_models(normalized)
        return jsonify({"ok": True, "rows": len(normalized), "metrics": artifacts["metrics"]})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@app.route("/api/export")
def api_export():
    if not FEEDBACK_CSV.exists():
        return jsonify({"ok": False, "error": "Chưa có dữ liệu phản hồi."}), 404
    return send_file(FEEDBACK_CSV, as_attachment=True, download_name="spam_feedback.csv")


@app.route("/api/update", methods=["POST"])
def api_update():
    if not FEEDBACK_CSV.exists():
        return jsonify({"ok": False, "error": "Chưa có phản hồi để cập nhật."}), 400

    feedback_rows = []
    with FEEDBACK_CSV.open("r", newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            label = str(row.get("label", "")).lower().strip()
            text = str(row.get("text", "")).strip()
            if label in ("spam", "ham") and text:
                feedback_rows.append({"label": label, "text": text})

    if not feedback_rows:
        return jsonify({"ok": False, "error": "Không có phản hồi hợp lệ."}), 400

    # Học lại toàn bộ dữ liệu gốc + dữ liệu phản hồi có nhãn.
    rows = load_source() + feedback_rows
    _, artifacts = train_models(rows, test_fraction=0.2)
    return jsonify({
        "ok": True,
        "message": f"Đã cập nhật từ {len(feedback_rows)} phản hồi.",
        "final_name": artifacts["final_name"],
        "cv_summary": artifacts["cv_summary"],
    })


@app.route("/api/feedback/count")
def api_feedback_count():
    count = 0
    if FEEDBACK_CSV.exists():
        with FEEDBACK_CSV.open("r", newline="", encoding="utf-8-sig") as f:
            count = sum(1 for row in csv.DictReader(f) if str(row.get("label", "")).lower() in ("spam", "ham") and row.get("text"))
    return jsonify({"ok": True, "count": count})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8080, debug=False)
