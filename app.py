from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import os

app = Flask(__name__)

# load model + encoders
model = joblib.load("delay_predictor_model.pkl")
le_line = joblib.load("line_encoder.pkl")
le_bound = joblib.load("bound_encoder.pkl")

FEATURES = ["Line", "Bound", "Min Gap", "Hour", "DayOfWeek", "Month"]

CSV_PATH = "TTC Bus Delay Data since 2025.csv"

# these will be built from the csv (if present)
LINE_TO_BOUNDS = {}
GAP_LOOKUP = {
    "line_bound_hour_dow": {},  # (line, bound, hour, dow) -> median
    "line_bound": {},           # (line, bound) -> median
    "line": {},                # line -> median
    "global": 10.0             # fallback
}
ALL_LINES = []


def safe_label_encode(le, value):
    value = str(value).strip()
    if value not in le.classes_:
        return None
    return int(le.transform([value])[0])


def build_maps_from_csv():
    global LINE_TO_BOUNDS, GAP_LOOKUP, ALL_LINES

    if not os.path.exists(CSV_PATH):
        print(f"warning: '{CSV_PATH}' not found. using fallback bounds + gap inference.")
        # fallback: allow any bound that existed globally in training
        LINE_TO_BOUNDS = {}
        ALL_LINES = []
        return

    print("building route/bound map + min gap lookup from csv...")

    df = pd.read_csv(CSV_PATH, encoding="latin1")

    # basic cleaning
    df["Line"] = df["Line"].astype(str).str.strip()
    df["Bound"] = df["Bound"].astype(str).str.strip().str.upper()

    # parse date/time -> hour/dow
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Hour"] = pd.to_datetime(df["Time"].astype(str), errors="coerce").dt.hour
    df["DayOfWeek"] = df["Date"].dt.dayofweek

    # make min gap numeric
    df["Min Gap"] = pd.to_numeric(df["Min Gap"], errors="coerce")

    # drop rows where critical fields are missing for mapping/inference
    df = df.dropna(subset=["Line", "Bound", "Hour", "DayOfWeek"])

    # route -> valid bounds mapping
    line_to_bounds = (
        df.groupby("Line")["Bound"]
        .apply(lambda s: sorted(set([b for b in s.dropna().tolist() if b in ["N", "S", "E", "W"]])))
        .to_dict()
    )
    LINE_TO_BOUNDS = line_to_bounds

    # list of lines for dropdown (sorted numerically when possible)
    def sort_key(x):
        try:
            return (0, int(x))
        except:
            return (1, x)

    ALL_LINES = sorted(LINE_TO_BOUNDS.keys(), key=sort_key)

    # global median for gap
    global_med = df["Min Gap"].median()
    if pd.isna(global_med):
        global_med = 10.0
    GAP_LOOKUP["global"] = float(global_med)

    # line-only median
    line_med = df.groupby("Line")["Min Gap"].median().dropna().to_dict()
    GAP_LOOKUP["line"] = {str(k): float(v) for k, v in line_med.items()}

    # line+bound median
    lb_med = df.groupby(["Line", "Bound"])["Min Gap"].median().dropna().to_dict()
    GAP_LOOKUP["line_bound"] = {(str(k[0]), str(k[1])): float(v) for k, v in lb_med.items()}

    # line+bound+hour+dow median (most specific)
    lbhw_med = df.groupby(["Line", "Bound", "Hour", "DayOfWeek"])["Min Gap"].median().dropna().to_dict()
    GAP_LOOKUP["line_bound_hour_dow"] = {(str(k[0]), str(k[1]), int(k[2]), int(k[3])): float(v) for k, v in lbhw_med.items()}

    print("done building maps")
    print("global min gap median:", GAP_LOOKUP["global"])
    print("routes mapped:", len(ALL_LINES))


def infer_min_gap(line, bound, hour, dow):
    line = str(line).strip()
    bound = str(bound).strip().upper()

    key1 = (line, bound, int(hour), int(dow))
    if key1 in GAP_LOOKUP["line_bound_hour_dow"]:
        return GAP_LOOKUP["line_bound_hour_dow"][key1]

    key2 = (line, bound)
    if key2 in GAP_LOOKUP["line_bound"]:
        return GAP_LOOKUP["line_bound"][key2]

    if line in GAP_LOOKUP["line"]:
        return GAP_LOOKUP["line"][line]

    return GAP_LOOKUP["global"]


# build maps once at startup
build_maps_from_csv()


@app.route("/", methods=["GET"])
def home():
    # if we have line list from csv, use it. else allow free typing.
    return render_template("index.html", lines=ALL_LINES)


@app.route("/bounds/<line>", methods=["GET"])
def bounds_for_line(line):
    line = str(line).strip()
    bounds = LINE_TO_BOUNDS.get(line, [])

    # fallback: if no csv mapping available, just show the global bounds from encoder
    if not bounds:
        # encoder classes might include other values; keep N/S/E/W if present
        enc_bounds = [b for b in le_bound.classes_.tolist() if b in ["N", "S", "E", "W"]]
        bounds = enc_bounds if enc_bounds else ["N", "S", "E", "W"]

    return jsonify({"line": line, "bounds": bounds})


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # get form inputs
        line_input = request.form.get("line", "").strip()
        bound_input = request.form.get("bound", "").strip().upper()
        date_input = request.form.get("date", "").strip()
        time_input = request.form.get("time", "").strip()

        if not all([line_input, bound_input, date_input, time_input]):
            return render_template("result.html", error="please fill in all fields")

        # parse date/time (html gives yyyy-mm-dd and hh:mm)
        dt = pd.to_datetime(f"{date_input} {time_input}", errors="coerce")
        if pd.isna(dt):
            return render_template("result.html", error="invalid date/time")

        hour = int(dt.hour)
        day_of_week = int(dt.dayofweek)
        month = int(dt.month)

        # infer min gap from training csv stats
        min_gap = float(infer_min_gap(line_input, bound_input, hour, day_of_week))

        # encode categorical inputs
        line_enc = safe_label_encode(le_line, line_input)
        if line_enc is None:
            return render_template("result.html", error=f"route/line '{line_input}' not found in training data")

        bound_enc = safe_label_encode(le_bound, bound_input)
        if bound_enc is None:
            return render_template("result.html", error=f"bound '{bound_input}' not found in training data")

        X = pd.DataFrame([{
            "Line": line_enc,
            "Bound": bound_enc,
            "Min Gap": min_gap,
            "Hour": hour,
            "DayOfWeek": day_of_week,
            "Month": month
        }], columns=FEATURES)

        pred = float(model.predict(X)[0])
        pred = max(0.0, pred)

        return render_template(
            "result.html",
            prediction=round(pred, 2),
            line=line_input,
            bound=bound_input,
            inferred_gap=round(min_gap, 2),
            date=date_input,
            time=time_input
        )

    except Exception as e:
        return render_template("result.html", error=f"error: {str(e)}")


if __name__ == "__main__":
    app.run(debug=True)