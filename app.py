import os
import pickle

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, "knn_new.pkl"), "rb") as f:
    model = pickle.load(f)

# Label encodings (alphabetical, as sklearn's LabelEncoder does).
# VERIFY these against your training notebook.
CHOICES = {
    "gender": ["female", "male", "other"],
    "course": ["b.com", "b.sc", "b.tech", "ba", "bba", "bca", "diploma"],
    "internet_access": ["no", "yes"],
    "sleep_quality": ["average", "good", "poor"],
    "study_method": ["coaching", "group study", "mixed", "online videos", "self-study"],
    "facility_rating": ["high", "low", "medium"],
    "exam_difficulty": ["easy", "hard", "moderate"],
}

# name: (min, max, step), taken from the training data
NUMBERS = {
    "age": (17, 24, 1),
    "study_hours": (0.08, 7.91, 0.01),
    "class_attendance": (40.6, 99.4, 0.1),
    "sleep_hours": (4.1, 9.9, 0.1),
}

PAGE = """
<!doctype html>
<html lang="en" data-theme="indigo">
<meta charset="utf-8">
<title>Exam Score Predictor</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@700&family=Figtree:wght@400;600&display=swap">
<style>
  :root { --bg:#eef0ff; --ink:#1d1b4b; --brand:#4338ca; --accent:#ffc83d; --card:#fff; --line:#cfd2f5; }
  [data-theme="teal"] { --bg:#e6f6f3; --ink:#0c3b39; --brand:#0f766e; --accent:#ff9f80; --line:#bfe3dc; }
  [data-theme="plum"] { --bg:#f8ecf6; --ink:#3b1140; --brand:#86198f; --accent:#a3e635; --line:#ebcbe7; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--ink); font:16px/1.5 Figtree, system-ui, sans-serif; }
  header { background:var(--brand); color:#fff; padding:2rem 1rem 5rem; }
  .wrap { max-width:860px; margin:auto; }
  h1 { font:700 clamp(2rem,6vw,3.2rem)/1.1 "Bricolage Grotesque", system-ui, sans-serif; margin:.5rem 0; }
  .themes { display:flex; gap:.6rem; justify-content:flex-end; }
  .themes button { width:28px; height:28px; border-radius:50%; border:2px solid #fff; cursor:pointer; }
  main { max-width:860px; margin:-3.5rem auto 2rem; padding:0 1rem; }
  .card { background:var(--card); border-radius:18px; padding:1.5rem; box-shadow:0 12px 30px #0002; }
  .result { background:var(--accent); color:#1b1b1b; margin-bottom:1rem; }
  .result strong { font:700 3.5rem/1 "Bricolage Grotesque", system-ui, sans-serif; }
  .bar { height:14px; background:#fff9; border-radius:9px; overflow:hidden; margin-top:.8rem; }
  .bar div { height:100%; background:var(--brand); }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:1rem; }
  label { font-weight:600; }
  input, select { display:block; width:100%; margin-top:.3rem; padding:.65rem; font:inherit; color:var(--ink);
                  background:#fff; border:2px solid var(--line); border-radius:10px; }
  :focus-visible { outline:3px solid var(--accent); outline-offset:2px; }
  .go { width:100%; margin-top:1.5rem; padding:.9rem; border:0; border-radius:12px; background:var(--brand);
        color:#fff; font:600 1.1rem Figtree, system-ui, sans-serif; cursor:pointer; }
  .go:hover { filter:brightness(1.15); }
</style>
<header><div class="wrap">
  <div class="themes">
    <button type="button" data-t="indigo" style="background:#4338ca" aria-label="Indigo theme"></button>
    <button type="button" data-t="teal" style="background:#0f766e" aria-label="Teal theme"></button>
    <button type="button" data-t="plum" style="background:#86198f" aria-label="Plum theme"></button>
  </div>
  <h1>Exam Score Predictor</h1>
  <p>Enter a student's details to estimate the exam score.</p>
</div></header>
<main>
  {% if result is not none %}
    <section class="card result" role="status">
      Predicted score<br><strong>{{ result }}</strong> out of 100
      <div class="bar"><div style="width:{{ result }}%"></div></div>
    </section>
  {% endif %}
  {% if error %}<p class="card" role="alert" style="color:#b91c1c">{{ error }}</p>{% endif %}
  <form method="post" class="card">
    <div class="grid">
    {% for name in features %}
      <label>{{ name.replace('_', ' ').capitalize() }}
      {% if name in choices %}
        <select name="{{ name }}">
          {% for c in choices[name] %}
            <option value="{{ c }}" {% if form.get(name) == c %}selected{% endif %}>{{ c }}</option>
          {% endfor %}
        </select>
      {% else %}
        {% set lo, hi, step = numbers[name] %}
        <input type="number" name="{{ name }}" min="{{ lo }}" max="{{ hi }}" step="{{ step }}"
               placeholder="{{ lo }} to {{ hi }}" value="{{ form.get(name, '') }}" required>
      {% endif %}
      </label>
    {% endfor %}
    </div>
    <button type="submit" class="go">Predict score</button>
  </form>
</main>
<script>
  const root = document.documentElement;
  try { root.dataset.theme = localStorage.getItem("theme") || "indigo"; } catch (e) {}
  document.querySelectorAll("[data-t]").forEach(b => b.onclick = () => {
    root.dataset.theme = b.dataset.t;
    try { localStorage.setItem("theme", b.dataset.t); } catch (e) {}
  });
</script>
</html>
"""


def encode(form):
    row = {}
    for name in model.feature_names_in_:
        if name in CHOICES:
            row[name] = CHOICES[name].index(form[name])
        else:
            lo, hi, _ = NUMBERS[name]
            value = float(form[name])
            if not lo <= value <= hi:
                raise ValueError(f"{name} must be between {lo} and {hi}")
            # sleep_hours was label encoded: 4.1 -> 0, ..., 9.9 -> 58
            row[name] = round((value - 4.1) * 10) if name == "sleep_hours" else value
    return pd.DataFrame([row])


@app.route("/", methods=["GET", "POST"])
def home():
    result = error = None
    if request.method == "POST":
        try:
            result = round(float(model.predict(encode(request.form))[0]), 2)
        except (KeyError, ValueError) as e:
            error = f"Invalid input: {e}"
    return render_template_string(
        PAGE, features=model.feature_names_in_, choices=CHOICES, numbers=NUMBERS,
        form=request.form, result=result, error=error,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
