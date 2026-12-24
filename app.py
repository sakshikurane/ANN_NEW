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
<title>Exam Score Predictor</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  body { font-family: system-ui, sans-serif; max-width: 420px; margin: 2rem auto; padding: 0 1rem; }
  label { display: block; margin-top: .8rem; text-transform: capitalize; }
  input, select, button { width: 100%; box-sizing: border-box; padding: .5rem; margin-top: .25rem; }
  button { margin-top: 1.2rem; }
</style>
<h1>Exam Score Predictor</h1>
{% if result is not none %}<h2>Predicted score: {{ result }}</h2>{% endif %}
{% if error %}<p style="color:crimson">{{ error }}</p>{% endif %}
<form method="post">
  {% for name in features %}
    <label>{{ name.replace('_', ' ') }}
    {% if name in choices %}
      <select name="{{ name }}">
        {% for c in choices[name] %}
          <option value="{{ c }}" {% if form.get(name) == c %}selected{% endif %}>{{ c }}</option>
        {% endfor %}
      </select>
    {% else %}
      {% set lo, hi, step = numbers[name] %}
      <input type="number" name="{{ name }}" min="{{ lo }}" max="{{ hi }}" step="{{ step }}"
             value="{{ form.get(name, '') }}" required>
    {% endif %}
    </label>
  {% endfor %}
  <button type="submit">Predict</button>
</form>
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
