import argparse
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
RESULTS_CSV = HERE / "Formula1_2026Season_RaceResults.csv"

CSV_SEASON = 2026
FIRST_YEAR = 2018
FORM_RACES = 5
N_TEST_RACES = 6
SELECT_K = 6
NC_FINISH = 21
BACK_OF_GRID = 20
NEXT_ROUND = 999

RAW_COLUMNS = ["season", "round", "race", "driver", "team", "grid", "position_text", "points"]
FORM_FEATURES = ["drv_form_finish", "drv_form_points", "drv_form_dnf", "drv_form_grid",
                 "drv_form_gain", "drv_wins", "team_form_points", "team_wins"]

TEAM_RULES = [
    ("racing bulls", "racing_bulls"), ("alphatauri", "racing_bulls"),
    ("toro rosso", "racing_bulls"), ("rb f1", "racing_bulls"),
    ("red bull", "red_bull"),
    ("aston martin", "aston_martin"), ("racing point", "aston_martin"),
    ("force india", "aston_martin"),
    ("alpine", "alpine"), ("renault", "alpine"),
    ("mclaren", "mclaren"), ("williams", "williams"), ("haas", "haas"),
    ("cadillac", "cadillac"),
    ("audi", "audi"), ("sauber", "audi"), ("alfa romeo", "audi"),
    ("ferrari", "ferrari"), ("mercedes", "mercedes"),
]


def today():
    return pd.Timestamp.today().normalize()


def stage(number, title):
    print(f"\n[{number}/5] {title}")
    print("-" * (len(title) + 6))


def strip_accents(text):
    return "".join(c for c in unicodedata.normalize("NFKD", str(text))
                   if not unicodedata.combining(c))


def driver_key(name):
    return strip_accents(name).lower().split()[-1]


def team_key(name):
    n = strip_accents(name).lower()
    for pattern, key in TEAM_RULES:
        if pattern in n:
            return key
    return n


def _ergast():
    try:
        import fastf1
        from fastf1.ergast import Ergast
    except ImportError:
        raise SystemExit("FastF1 is not installed. Run:\n"
                         "  py -3.14 -m pip install --upgrade fastf1 pandas scikit-learn")
    fastf1.logger.set_log_level("ERROR")
    return Ergast()


def with_retry(call, tries=4):
    for attempt in range(tries):
        try:
            return call()
        except Exception as err:
            if "Too Many Requests" in str(err) and attempt < tries - 1:
                wait = 20 * (attempt + 1)
                print(f"  API rate limit hit, waiting {wait}s and retrying ...")
                time.sleep(wait)
            else:
                raise


def read_results_csv(path):
    raw = pd.read_csv(path)
    rounds = {track: i + 1 for i, track in enumerate(raw["Track"].drop_duplicates())}
    return pd.DataFrame({
        "season": CSV_SEASON,
        "round": raw["Track"].map(rounds),
        "race": raw["Track"],
        "driver": raw["Driver"],
        "team": raw["Team"],
        "grid": raw["Starting Grid"],
        "position_text": raw["Position"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True),
        "points": raw["Points"],
    })


def fetch_season(year):
    resp = with_retry(lambda: _ergast().get_race_results(season=year, limit=100))
    frames = []
    while True:
        for (_, info), res in zip(resp.description.iterrows(), resp.content):
            frames.append(pd.DataFrame({
                "season": int(info["season"]),
                "round": int(info["round"]),
                "race": info["raceName"],
                "driver": res["givenName"] + " " + res["familyName"],
                "team": res["constructorName"],
                "grid": res["grid"],
                "position_text": res["positionText"].astype(str),
                "points": res["points"],
            }))
        try:
            resp = with_retry(resp.get_next_result_page)
            time.sleep(1.0)
        except ValueError:
            break
    if not frames:
        return pd.DataFrame(columns=RAW_COLUMNS)
    return pd.concat(frames, ignore_index=True)


def read_cached_season(file):
    season = pd.read_csv(file)
    if "position_text" not in season.columns:
        classified = season["finish"] < NC_FINISH
        season["position_text"] = np.where(classified, season["finish"].fillna(0).astype(int).astype(str), "R")
    return season[RAW_COLUMNS]


def fetch_history(first_year, last_year, refresh):
    folder = HERE / "f1_history"
    folder.mkdir(exist_ok=True)
    frames, missing = [], []
    for year in range(first_year, last_year + 1):
        file = folder / f"season_{year}.csv"
        if file.exists() and not refresh:
            frames.append(read_cached_season(file))
            continue
        print(f"  downloading {year} ...")
        try:
            season = fetch_season(year)
        except Exception as err:
            print(f"  could not download {year}: {str(err)[:100]}")
            if "Too Many Requests" in str(err):
                print("  The free API is rate-limiting you. Stopping; wait 10-60 minutes and run again.")
                missing.extend(range(year, last_year + 1))
                break
            missing.append(year)
            continue
        if len(season):
            season.to_csv(file, index=False)
            frames.append(season)
    if missing:
        print(f"WARNING: seasons not downloaded: {missing}. "
              f"Run the script again later - finished seasons are kept.")
    if not frames:
        raise RuntimeError("no historical data available")
    return pd.concat(frames, ignore_index=True)


def get_next_race(season):
    try:
        schedule = with_retry(lambda: _ergast().get_race_schedule(season=season))
        upcoming = schedule[schedule["raceDate"] >= today()]
        if not upcoming.empty:
            return upcoming.iloc[0]
    except Exception as err:
        print(f"  (Ergast calendar failed: {err}; trying the FastF1 event schedule)")
    import fastf1
    events = fastf1.get_event_schedule(season, include_testing=False)
    upcoming = events[events["EventDate"] >= today()]
    if upcoming.empty:
        return None
    ev = upcoming.iloc[0]
    return pd.Series({"raceName": ev["EventName"], "round": int(ev["RoundNumber"]),
                      "raceDate": ev["EventDate"]})


def fetch_qualifying_fastf1(season, race_name):
    _ergast()
    import fastf1
    session = fastf1.get_session(season, race_name, "Q")
    session.load(laps=False, telemetry=False, weather=False, messages=False)
    res = session.results
    if res is None or len(res) == 0 or res["Position"].isna().all():
        return None
    return pd.DataFrame({
        "driver": res["FullName"].to_numpy(),
        "team": res["TeamName"].to_numpy(),
        "grid": res["Position"].to_numpy(),
    })


def fetch_qualifying_ergast(season, rnd):
    q = with_retry(lambda: _ergast().get_qualifying_results(season=season, round=rnd))
    if len(q.content) == 0 or len(q.content[0]) == 0:
        return None
    res = q.content[0]
    return pd.DataFrame({
        "driver": res["givenName"] + " " + res["familyName"],
        "team": res["constructorName"],
        "grid": res["position"],
    })


def fetch_qualifying(season, race_name, rnd):
    for source, getter in [("FastF1 qualifying session", lambda: fetch_qualifying_fastf1(season, race_name)),
                           ("Ergast qualifying result", lambda: fetch_qualifying_ergast(season, rnd))]:
        try:
            grid = getter()
            if grid is not None and len(grid) > 0:
                return grid, f"{source} (grid penalties not included)"
        except Exception as err:
            print(f"  ({source} not available yet: {str(err)[:90]})")
    return None, None


def read_manual_grid(path):
    grid = pd.read_csv(path)
    grid.columns = [c.strip().lower() for c in grid.columns]
    if not {"driver", "grid"} <= set(grid.columns):
        raise SystemExit("The grid file needs the columns: Driver,Grid (Team is optional)")
    return grid


def extract_data(args):
    season = CSV_SEASON
    if Path(args.csv).exists():
        current = read_results_csv(args.csv)
        print(f"Loaded {current['round'].nunique()} races of {season} from {Path(args.csv).name}")
    elif not args.offline:
        season = today().year
        print(f"No CSV found, downloading {season} ...")
        current = fetch_season(season)
    else:
        raise SystemExit(f"Results CSV not found: {args.csv}")

    history = pd.DataFrame(columns=RAW_COLUMNS)
    if not args.offline:
        try:
            history = fetch_history(args.from_year, season - 1, args.refresh)
        except Exception as err:
            print(f"WARNING: could not download history ({err}).\n"
                  f"         Continuing with {season} data only - predictions will be weaker.")

    next_race = None
    if not args.offline:
        try:
            next_race = get_next_race(season)
        except Exception as err:
            print(f"WARNING: could not read the {season} calendar ({err}).")
    race_name, race_info = "next race", ""
    if next_race is not None:
        race_name = next_race["raceName"]
        race_info = f" (round {next_race['round']}, {next_race['raceDate']:%d %b %Y})"

    grid, grid_note = None, "no grid available -> form-only model (re-run after qualifying)"
    if args.grid:
        grid, grid_note = read_manual_grid(args.grid), f"grid from {args.grid}"
    elif next_race is not None:
        print(f"Looking for the {race_name} qualifying result ...")
        grid, note = fetch_qualifying(season, race_name, int(next_race["round"]))
        if grid is not None:
            grid_note = note
        else:
            print("  Could not load qualifying (not published yet, or the servers refused the request).\n"
                  "  If qualifying is finished, wait a few minutes and run again, or use --grid.")

    print(f"Extracted {len(history)} historical rows and {len(current)} rows of {season}")
    return {"season": season, "history": history, "current": current,
            "race_name": race_name, "race_info": race_info,
            "grid": grid, "grid_note": grid_note}


def clean_data(history, current):
    frames = [f for f in (history, current) if not f.empty]
    data = pd.concat(frames, ignore_index=True)
    rows_before = len(data)

    data = data.dropna(subset=["season", "round", "driver", "team"]).copy()
    data["driver"] = data["driver"].astype(str).str.strip()
    data["team"] = data["team"].astype(str).str.strip()
    data["season"] = data["season"].astype(int)
    data["round"] = data["round"].astype(int)

    data["grid"] = pd.to_numeric(data["grid"], errors="coerce")
    data["grid"] = data["grid"].replace(0, BACK_OF_GRID).fillna(BACK_OF_GRID)

    is_classified = data["position_text"].astype(str).str.isdigit()
    data["finish"] = np.where(is_classified, pd.to_numeric(data["position_text"], errors="coerce"), NC_FINISH)
    data["finish"] = data["finish"].astype(float)

    data["points"] = pd.to_numeric(data["points"], errors="coerce").fillna(0.0)

    data = data.drop_duplicates(subset=["season", "round", "driver"], keep="last")

    data["driver_key"] = data["driver"].map(driver_key)
    data["team_key"] = data["team"].map(team_key)
    data = data.sort_values(["season", "round"]).reset_index(drop=True)

    dnf_rate = (data["finish"] >= NC_FINISH).mean()
    print(f"Rows: {rows_before} -> {len(data)} after cleaning")
    print(f"Seasons: {data['season'].min()}-{data['season'].max()} | races: "
          f"{data.groupby(['season', 'round']).ngroups} | drivers: {data['driver_key'].nunique()} | "
          f"DNF/NC rate: {dnf_rate:.1%}")
    return data[["season", "round", "race", "driver", "team", "grid", "finish", "points",
                 "driver_key", "team_key"]]


def clean_grid(known, grid):
    last_season = known["season"].max()
    last_round = known.loc[known["season"] == last_season, "round"].max()
    last_race = known[(known["season"] == last_season) & (known["round"] == last_round)]

    if grid is None:
        entries = last_race[["driver", "team"]].copy()
        entries["grid"] = np.nan
        print(f"No grid: using the {len(entries)} drivers of the last race")
        return entries.reset_index(drop=True)

    last_team = known.groupby("driver_key")["team"].last()
    last_name = known.groupby("driver_key")["driver"].last()

    entries = grid.copy()
    keys = entries["driver"].map(driver_key)
    fallback = entries["team"] if "team" in entries.columns else "unknown"
    entries["team"] = keys.map(last_team).fillna(fallback)
    entries["driver"] = keys.map(last_name).fillna(entries["driver"])
    entries["grid"] = pd.to_numeric(entries["grid"], errors="coerce").replace(0, BACK_OF_GRID)
    entries = entries.dropna(subset=["grid"])[["driver", "team", "grid"]]

    missing = last_race[~last_race["driver"].map(driver_key).isin(keys)]
    if len(missing):
        total = max(len(last_race), len(entries) + len(missing))
        taken = set(entries["grid"].astype(int))
        free = [pos for pos in range(1, total + 1) if pos not in taken]
        fill = float(np.mean(free)) if free else float(total)
        extra = missing[["driver", "team"]].assign(grid=fill)
        names = ", ".join(strip_accents(d) for d in extra["driver"])
        print(f"  Note: grid positions not known for: {names}\n"
              f"        they are given the average free slot (P{fill:.1f}).")
        entries = pd.concat([entries, extra], ignore_index=True)
    print(f"Grid for the next race: {len(entries)} drivers")
    return entries.reset_index(drop=True)


def build_features(known, entries, season, race_name):
    upcoming = entries.assign(season=season, round=NEXT_ROUND, race=race_name,
                              finish=np.nan, points=np.nan)
    upcoming["driver_key"] = upcoming["driver"].map(driver_key)
    upcoming["team_key"] = upcoming["team"].map(team_key)

    d = pd.concat([known, upcoming], ignore_index=True)
    d = d.sort_values(["season", "round"]).reset_index(drop=True)
    d["race_id"] = d["season"] * 1000 + d["round"]
    d["win"] = (d["finish"] == 1).astype(float).where(d["finish"].notna())
    d["dnf"] = (d["finish"] >= NC_FINISH).astype(float).where(d["finish"].notna())
    d["gain"] = d["grid"] - d["finish"]

    def recent_mean(s):
        return s.shift().rolling(FORM_RACES, min_periods=1).mean()

    def wins_so_far(s):
        return s.shift().fillna(0).cumsum()

    by_driver = d.groupby(["season", "driver_key"], sort=False)
    d["drv_form_finish"] = by_driver["finish"].transform(recent_mean)
    d["drv_form_points"] = by_driver["points"].transform(recent_mean)
    d["drv_form_dnf"] = by_driver["dnf"].transform(recent_mean)
    d["drv_form_grid"] = by_driver["grid"].transform(recent_mean)
    d["drv_form_gain"] = by_driver["gain"].transform(recent_mean)
    d["drv_wins"] = by_driver["win"].transform(wins_so_far)

    team = (d.groupby(["season", "round", "team_key"], sort=False)
              .agg(team_points=("points", "mean"), team_win=("win", "max"))
              .reset_index())
    by_team = team.groupby(["season", "team_key"], sort=False)
    team["team_form_points"] = by_team["team_points"].transform(recent_mean)
    team["team_wins"] = by_team["team_win"].transform(wins_so_far)

    d = d.merge(team[["season", "round", "team_key", "team_form_points", "team_wins"]],
                on=["season", "round", "team_key"], how="left")

    labeled = d[d["win"].notna()]
    future = d[d["win"].isna()]
    candidates = (["grid"] if entries["grid"].notna().any() else []) + FORM_FEATURES
    return labeled, future, candidates


def select_features(data, candidates, k=SELECT_K):
    values = data[candidates]
    values = values.fillna(values.median()).fillna(0)
    scores, _ = f_classif(values, data["win"])
    ranking = pd.Series(scores, index=candidates).fillna(0).sort_values(ascending=False)
    return list(ranking.index[:k]), ranking


def make_models():
    return {
        "Logistic Regression": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000)),
        ]),
        "Random Forest": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                             random_state=42, n_jobs=-1)),
        ]),
    }


def win_probabilities(model, rows, features):
    p = pd.Series(model.predict_proba(rows[features])[:, 1], index=rows.index)
    return p / p.groupby(rows["race_id"]).transform("sum")


def evaluate_models(data, candidates):
    race_ids = sorted(data["race_id"].unique())
    if len(race_ids) < N_TEST_RACES + 5:
        print("Not enough races for a back-test, skipping it.")
        return
    test_ids = race_ids[-N_TEST_RACES:]
    train = data[~data["race_id"].isin(test_ids)]
    test = data[data["race_id"].isin(test_ids)].copy()

    features, _ = select_features(train, candidates)
    names = list(make_models())
    for name, model in make_models().items():
        model.fit(train[features], train["win"])
        test[name] = win_probabilities(model, test, features)
    test["Both models"] = test[names].mean(axis=1)

    use_grid = "grid" in candidates
    test["Baseline"] = -test["grid"] if use_grid else -test["drv_form_finish"].fillna(99)
    label = "Pole sitter" if use_grid else "Best recent form"

    print(f"Back-test on the last {N_TEST_RACES} races "
          f"(trained on {train['race_id'].nunique()} earlier races):")
    print(f"  {'':<22}{'picked the winner':>18}{'winner in top 3':>18}")
    for col, title in [("Baseline", f"Baseline: {label}")] + [(n, n) for n in names + ["Both models"]]:
        top1 = test.loc[test.groupby("race_id")[col].idxmax()]["win"].sum()
        rank = test.groupby("race_id")[col].rank(ascending=False, method="first")
        top3 = test[(rank <= 3) & (test["win"] == 1)]["win"].sum()
        print(f"  {title:<22}{int(top1):>14}/{N_TEST_RACES}{int(top3):>14}/{N_TEST_RACES}")


def train_models(data, features):
    models = make_models()
    for name, model in models.items():
        model.fit(data[features], data["win"])
        print(f"Trained {name} on {len(data)} driver entries")
    return models


def predict_next_race(models, future, features, race_name, race_info, grid_note):
    names = list(models)
    out = future[["driver", "team", "grid"]].copy()
    for name, model in models.items():
        out[name] = win_probabilities(model, future, features) * 100
    out["Win chance %"] = out[names].mean(axis=1)
    out = out.sort_values("Win chance %", ascending=False).reset_index(drop=True)

    print(f"\n=== {race_name}{race_info} ===")
    print(f"Grid: {grid_note}\n")
    table = out.head(10).copy()
    table["driver"] = table["driver"].map(strip_accents)
    table["grid"] = table["grid"].map(lambda g: "-" if pd.isna(g) else str(int(g)))
    table = table.rename(columns={"driver": "Driver", "team": "Team", "grid": "Grid",
                                  "Logistic Regression": "LogReg %", "Random Forest": "RForest %"})
    print(table.round(1).to_string(index=False))
    top = out.iloc[0]
    print(f"\nPredicted winner of the {race_name}: "
          f"{strip_accents(top['driver'])} ({top['Win chance %']:.0f}%)")


def main():
    ap = argparse.ArgumentParser(description="F1 next-race winner predictor")
    ap.add_argument("--csv", default=str(RESULTS_CSV))
    ap.add_argument("--grid")
    ap.add_argument("--from-year", type=int, default=FIRST_YEAR)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()

    stage(1, "Data extraction")
    extracted = extract_data(args)

    stage(2, "Data cleaning")
    known = clean_data(extracted["history"], extracted["current"])
    entries = clean_grid(known, extracted["grid"])

    stage(3, "Feature engineering and selection")
    labeled, future, candidates = build_features(known, entries, extracted["season"],
                                                 extracted["race_name"])
    features, ranking = select_features(labeled, candidates)
    print(f"Candidate features: {len(candidates)} | selected: {len(features)} (ANOVA F-score)")
    for name, score in ranking.items():
        print(f"  {'*' if name in features else ' '} {name:<18}{score:>10.1f}")

    stage(4, "Model training")
    evaluate_models(labeled, candidates)
    print()
    models = train_models(labeled, features)

    stage(5, "Prediction")
    predict_next_race(models, future, features, extracted["race_name"],
                      extracted["race_info"], extracted["grid_note"])


if __name__ == "__main__":
    main()
