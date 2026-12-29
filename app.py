from flask import Flask, render_template, request, redirect, url_for, flash, send_file
import csv, io, json, math, random
from collections import Counter, defaultdict
from datetime import datetime
import numpy as np
import pandas as pd
from learning import analyze_game_history, adaptive_probabilities

from database import (
    init_db, create_game, get_games, get_game,
    save_round, rename_item, create_pending_round,
    get_pending_round, evaluate_pending_round, get_learning_history
)

app = Flask(__name__)
app.secret_key = "change-this-secret-key"

init_db()

def parse_sequence(raw):
    import re
    if not raw:
        return []
    parts = re.split(r"[,،;؛|\\n\\r\\t]+", raw)
    return [value.strip() for value in parts if value.strip()]


def parse_prior(raw, labels):
    """Parse optional comma-separated probabilities in label order, e.g. 50,50."""
    if not raw.strip():
        return None
    try:
        vals = [float(x.strip()) for x in raw.replace(";", ",").split(",") if x.strip()]
        if len(vals) != len(labels) or any(v < 0 for v in vals) or sum(vals) <= 0:
            return None
        arr = np.array(vals, dtype=float)
        return arr / arr.sum()
    except Exception:
        return None

def normalize(d, labels):
    vals = np.array([max(0.0, float(d.get(x, 0.0))) for x in labels], dtype=float)
    if vals.sum() <= 0:
        return np.ones(len(labels)) / max(1, len(labels))
    return vals / vals.sum()

def predict_frequency(history, labels, alpha=1.0, prior=None):
    counts = Counter(history)
    base = prior if prior is not None else np.ones(len(labels)) / len(labels)
    vals = np.array([counts[x] for x in labels], dtype=float) + alpha * base
    return vals / vals.sum()

def predict_markov(history, labels, order=1, alpha=1.0, prior=None):
    base = prior if prior is not None else np.ones(len(labels)) / len(labels)
    if len(history) < order:
        return predict_frequency(history, labels, alpha, prior)
    key = tuple(history[-order:])
    counts = Counter()
    for i in range(order, len(history)):
        if tuple(history[i-order:i]) == key:
            counts[history[i]] += 1
    vals = np.array([counts[x] for x in labels], dtype=float) + alpha * base
    return vals / vals.sum()

def log_loss(p, actual, labels):
    idx = labels.index(actual)
    return -math.log(max(float(p[idx]), 1e-12))

def brier_score(p, actual, labels):
    target = np.array([1.0 if x == actual else 0.0 for x in labels])
    return float(np.mean((p - target) ** 2))

def walk_forward(history, labels, prior=None, min_train=8):
    """Prequential evaluation: each prediction only sees earlier observations."""
    rows = []
    models = ["frequency", "markov1", "markov2"]
    cumulative = {m: 0.0 for m in models}
    counts = {m: 0 for m in models}
    for i in range(min(min_train, len(history)), len(history)):
        train = history[:i]
        actual = history[i]
        preds = {
            "frequency": predict_frequency(train, labels, prior=prior),
            "markov1": predict_markov(train, labels, 1, prior=prior),
            "markov2": predict_markov(train, labels, 2, prior=prior),
        }
        # Online exponential weighting: weights use only previous validation losses.
        losses = {m: cumulative[m] / counts[m] if counts[m] else math.log(len(labels)) for m in models}
        raww = np.array([math.exp(-losses[m]) for m in models])
        weights = raww / raww.sum()
        blended = sum(weights[j] * preds[m] for j, m in enumerate(models))
        rows.append({
            "index": i + 1,
            "actual": actual,
            "prediction": labels[int(np.argmax(blended))],
            "probability": float(np.max(blended)),
            "correct": labels[int(np.argmax(blended))] == actual,
            "brier": brier_score(blended, actual, labels),
            "logloss": log_loss(blended, actual, labels)
        })
        for m in models:
            cumulative[m] += log_loss(preds[m], actual, labels)
            counts[m] += 1
    return rows

def runs_test(sequence):
    if len(sequence) < 2 or len(set(sequence)) < 2:
        return None
    n1 = sum(x == sequence[0] for x in sequence) if len(set(sequence)) == 1 else None
    counts = Counter(sequence)
    n = len(sequence)
    # Binary exact runs test only; for >2 categories report not applicable.
    if len(counts) != 2:
        return {"applicable": False, "message": "اختبار عدد التتابعات المعروض هنا مخصص لفئتين فقط."}
    a, b = list(counts.values())
    observed = 1 + sum(sequence[i] != sequence[i-1] for i in range(1, n))
    expected = 1 + (2*a*b)/n
    variance = (2*a*b*(2*a*b-n))/(n*n*(n-1)) if n > 1 else 0
    z = (observed - expected) / math.sqrt(variance) if variance > 0 else 0
    # Approximate two-sided p-value via normal CDF.
    p = math.erfc(abs(z)/math.sqrt(2))
    return {"applicable": True, "runs": observed, "expected": expected, "z": z, "p_value": p}

def analyze(history, prior=None):
    labels = list(dict.fromkeys(history))
    if len(labels) < 2:
        return {"error": "أدخل نتيجتين مختلفتين على الأقل حتى يمكن بناء مقارنة احتمالية."}
    freq = Counter(history)
    global_p = predict_frequency(history, labels, prior=prior)
    p1 = predict_markov(history, labels, 1, prior=prior)
    p2 = predict_markov(history, labels, 2, prior=prior)
    models = {
        "التكرار العام": global_p,
        "ماركوف (خطوة واحدة)": p1,
        "ماركوف (خطوتان)": p2
    }
    # Current ensemble weights based on prequential validation performance.
    validation = walk_forward(history, labels, prior)
    model_losses = defaultdict(list)
    for i in range(min(8, len(history)), len(history)):
        train = history[:i]
        actual = history[i]
        for name, fn in [
            ("التكرار العام", lambda: predict_frequency(train, labels, prior=prior)),
            ("ماركوف (خطوة واحدة)", lambda: predict_markov(train, labels, 1, prior=prior)),
            ("ماركوف (خطوتان)", lambda: predict_markov(train, labels, 2, prior=prior))
        ]:
            model_losses[name].append(log_loss(fn(), actual, labels))
    model_names = list(models.keys())
    baseline_loss = math.log(len(labels))
    avg = {
        name: (float(np.mean(model_losses[name])) if model_losses[name] else baseline_loss)
        for name in model_names
    }
    weights_raw = np.array([math.exp(-avg[name]) for name in model_names])
    weights = weights_raw / weights_raw.sum()
    ensemble = sum(weights[j] * models[k] for j, k in enumerate(models))
    test_n = len(validation)
    accuracy = (sum(r["correct"] for r in validation) / test_n * 100) if test_n else None
    mean_brier = float(np.mean([r["brier"] for r in validation])) if test_n else None
    mean_logloss = float(np.mean([r["logloss"] for r in validation])) if test_n else None
    return {
        "labels": labels,
        "counts": {k: int(freq[k]) for k in labels},
        "percentages": {k: float(freq[k] / len(history) * 100) for k in labels},
        "models": {name: {k: float(v[j] * 100) for j, k in enumerate(labels)} for name, v in models.items()},
        "ensemble": {k: float(ensemble[j] * 100) for j, k in enumerate(labels)},
        "best": labels[int(np.argmax(ensemble))],
        "best_probability": float(np.max(ensemble) * 100),
        "validation": validation,
        "accuracy": accuracy,
        "brier": mean_brier,
        "logloss": mean_logloss,
        "runs": runs_test(history),
        "sample_size": len(history),
        "validation_size": test_n,
        "warning": "التوزيع الاحتمالي تقدير من البيانات وليس ضماناً. إذا كانت النتائج مستقلة ومتساوية الاحتمال فلن تمنح السجلات السابقة أفضلية تنبؤية موثوقة."
    }

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    history_text = ""
    prior_text = ""
    if request.method == "POST":
        history_text = request.form.get("history", "")
        prior_text = request.form.get("prior", "")
        history = parse_sequence(history_text)
        if len(history) < 10:
            flash("لتحليل أولي مفيد، أدخل 10 نتائج على الأقل. يمكن تشغيل التحليل بعينة أصغر لكن الثقة ستكون محدودة.", "warning")
        if len(history) >= 2:
            labels = list(dict.fromkeys(history))
            prior = parse_prior(prior_text, labels)
            if prior_text.strip() and prior is None:
                flash("تعذر فهم الاحتمالات الأولية. أدخل احتمالاً لكل فئة حسب ترتيب ظهورها في السجل، مثل 50,50.", "warning")
            result = analyze(history, prior)
    return render_template("index.html", result=result, history_text=history_text, prior_text=prior_text)

@app.route("/import", methods=["POST"])
def import_file():
    file = request.files.get("file")
    if not file or not file.filename:
        flash("اختر ملف CSV أو TXT أولاً.", "error")
        return redirect(url_for("index"))
    try:
        content = file.read().decode("utf-8-sig")
        if file.filename.lower().endswith(".csv"):
            df = pd.read_csv(io.StringIO(content), header=None)
            vals = df.astype(str).values.flatten().tolist()
        else:
            vals = parse_sequence(content)
        vals = [v.strip() for v in vals if v.strip() and v.strip().lower() != "nan"]
        if len(vals) < 2:
            raise ValueError("الملف لا يحتوي على نتائج كافية.")
        return render_template("index.html", result=analyze(vals), history_text=", ".join(vals), prior_text="")
    except Exception as e:
        flash(f"لم نتمكن من قراءة الملف: {e}", "error")
        return redirect(url_for("index"))

@app.route("/sample.csv")
def sample():
    return send_file("sample.csv", as_attachment=True)


def generate_synthetic(history, length, method="hybrid", seed=None, block_size=3):
    """Generate synthetic sequences by random sampling, never argmax prediction."""
    rng = np.random.default_rng(seed)
    labels = list(dict.fromkeys(history))
    counts = Counter(history)
    probs = np.array([counts[x] for x in labels], dtype=float)
    probs /= probs.sum()

    transitions = defaultdict(Counter)
    for a, b in zip(history[:-1], history[1:]):
        transitions[a][b] += 1

    def random_next(previous=None):
        row = transitions.get(previous, Counter())
        if not row:
            return str(rng.choice(labels, p=probs))
        weights = np.array([row[x] for x in labels], dtype=float)
        weights /= weights.sum()
        return str(rng.choice(labels, p=weights))

    output = []

    if method == "frequency":
        output = rng.choice(labels, size=length, p=probs).tolist()

    elif method == "markov":
        current = str(rng.choice(labels, p=probs))
        output.append(current)
        while len(output) < length:
            current = random_next(current)
            output.append(current)

    elif method == "blocks":
        while len(output) < length:
            start = int(rng.integers(0, len(history)))
            size = min(block_size, length - len(output))
            for j in range(size):
                output.append(history[(start + j) % len(history)])

    elif method == "ngram":
        # Build context models of orders 1, 2 and 3.
        models = {1: defaultdict(Counter),
                  2: defaultdict(Counter),
                  3: defaultdict(Counter)}

        for order in (1, 2, 3):
            for i in range(order, len(history)):
                context = tuple(history[i-order:i])
                models[order][context][history[i]] += 1

        # Start from a randomly selected historical symbol.
        output.append(str(rng.choice(labels, p=probs)))

        while len(output) < length:
            selected = None

            # Back off from the longest context to the shortest.
            for order in range(min(3, len(output)), 0, -1):
                context = tuple(output[-order:])
                row = models[order].get(context)

                if row:
                    choices = list(row.keys())
                    weights = np.array(
                        [row[x] for x in choices], dtype=float
                    )
                    weights /= weights.sum()
                    selected = str(rng.choice(choices, p=weights))
                    break

            if selected is None:
                selected = str(rng.choice(labels, p=probs))

            output.append(selected)

    else:  # hybrid
        current = str(rng.choice(labels, p=probs))
        output.append(current)
        while len(output) < length:
            if rng.random() < 0.60:
                start = int(rng.integers(0, len(history)))
                size = min(int(rng.integers(2, block_size + 1)), length - len(output))
                chunk = [history[(start + j) % len(history)] for j in range(size)]
                output.extend(chunk)
                current = output[-1]
            else:
                current = random_next(current)
                output.append(current)

    return output[:length]


@app.route("/generator", methods=["GET", "POST"])
def generator():
    generated = None
    history_text = ""
    length = 100
    method = "hybrid"
    labels = []
    source_counts = {}
    generated_counts = {}
    error = None

    if request.method == "POST":
        history_text = request.form.get("history", "")
        method = request.form.get("method", "hybrid")
        try:
            length = int(request.form.get("length", 100))
            if length < 1 or length > 10000:
                raise ValueError("عدد النتائج يجب أن يكون بين 1 و10000.")
            history = parse_sequence(history_text)
            if len(history) < 5:
                raise ValueError("أدخل خمس نتائج سابقة على الأقل.")
            if method not in ("frequency", "markov", "blocks", "hybrid", "ngram"):
                method = "hybrid"

            generated = generate_synthetic(history, length, method)
            labels = list(dict.fromkeys(history))
            source_counts = dict(Counter(history))
            generated_counts = dict(Counter(generated))
        except Exception as e:
            error = str(e)

    return render_template(
        "generator.html",
        generated=generated,
        history_text=history_text,
        length=length,
        method=method,
        labels=labels,
        source_counts=source_counts,
        generated_counts=generated_counts,
        error=error
    )



@app.route("/games")
def games():
    return render_template("games.html", games=get_games())


@app.route("/games/create", methods=["POST"])
def create_game_route():
    name = request.form.get("name", "").strip()
    labels = parse_sequence(request.form.get("labels", ""))
    try:
        item_count = int(request.form.get("item_count", 3))
        if not name:
            raise ValueError("اكتب اسم اللعبة.")
        if item_count < 3 or item_count > 8:
            raise ValueError("عدد العناصر يجب أن يكون بين 3 و8.")
        if len(labels) != item_count:
            raise ValueError(f"أدخل {item_count} أسماء بالضبط.")
        if len(set(labels)) != len(labels):
            raise ValueError("لا تكرر اسم العنصر داخل اللعبة.")

        create_game(name, labels)
        flash("تم إنشاء اللعبة وحفظها بنجاح.", "success")
    except ValueError as e:
        flash(str(e), "error")

    return redirect(url_for("games"))



@app.route("/games/<int:game_id>")
def game_detail(game_id):
    data = get_game(game_id)
    if not data:
        flash("اللعبة غير موجودة.", "error")
        return redirect(url_for("games"))

    pending = get_pending_round(game_id)

    history = get_learning_history(game_id)
    labels = [item["label"] for item in data["items"]]
    learning = analyze_game_history(history, labels)

    return render_template(
        "game_detail.html",
        data=data,
        pending=pending,
        learning=learning
    )



@app.route("/games/<int:game_id>/generate", methods=["POST"])
@app.route("/games/<int:game_id>/generate", methods=["POST"])
def generate_game_round(game_id):
    data = get_game(game_id)
    if not data:
        flash("اللعبة غير موجودة.", "error")
        return redirect(url_for("games"))

    items = [item for item in data["items"] if item["active"]]

    if not items:
        flash("لا توجد عناصر نشطة للتوليد.", "error")
        return redirect(url_for("game_detail", game_id=game_id))

    try:
        history = get_learning_history(game_id)
        labels = [item["label"] for item in items]

        probabilities = adaptive_probabilities(history, labels)

        weights = [
            probabilities[item["label"]]
            for item in items
        ]

        selected = random.choices(
            items,
            weights=weights,
            k=1
        )[0]

        saved_probabilities = {
            str(item["id"]): probabilities[item["label"]]
            for item in items
        }

        create_pending_round(
            game_id,
            selected["id"],
            probabilities=saved_probabilities
        )

    except ValueError as e:
        flash(str(e), "warning")

    return redirect(url_for("game_detail", game_id=game_id))















@app.route("/games/<int:game_id>/evaluate", methods=["POST"])
def evaluate_game_round(game_id):
    data = get_game(game_id)
    if not data:
        flash("اللعبة غير موجودة.", "error")
        return redirect(url_for("games"))

    try:
        result = request.form.get("result")
        if result == "correct":
            pending = get_pending_round(game_id)
            if not pending:
                raise ValueError("لا توجد جولة تنتظر التقييم.")
            actual_id = pending["generated_item_id"]
        elif result == "wrong":
            actual_id = int(request.form.get("actual_item_id", "0"))
        else:
            raise ValueError("اختر صحيح أو خطأ.")

        correct = evaluate_pending_round(game_id, actual_id)
        flash(
            "تم تسجيل النتيجة بنجاح." if correct
            else "تم حفظ النتيجة الحقيقية وتحديث السجل.",
            "success"
        )
    except (ValueError, TypeError) as e:
        flash(str(e), "error")

    return redirect(url_for("game_detail", game_id=game_id))

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
