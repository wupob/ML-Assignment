"""Data loading and feature construction for the F1 podium-prediction task.

The analysis table has one row per (race, driver) and contains only information
that is known before the race starts (qualifying results, starting grid,
driver/team history up to the previous race). Post-race columns are used only
to build the label.
"""
import io
import os
import urllib.request
import zipfile

import numpy as np
import pandas as pd

# tables used by the project
TABLES = ["results", "races", "drivers", "constructors", "circuits", "status", "qualifying"]

# public copy of the 7 CSV files (Kaggle version of January 2025, seasons 1950-2024)
# stored in the project repository so that the notebook always uses the same version
DATA_URL = "https://github.com/wupob/ML-Assignment/raw/main/data/f1_raw.zip"
KAGGLE_DATASET = "rohanrao/formula-1-world-championship-1950-2020"

# feature groups
RACE_LEVEL_NUM = ["year", "round", "lat", "lng", "alt"]
RACE_LEVEL_CAT = ["country"]
FORM_COLS = ["drv_form5", "team_form5"]
NUM_COLS = ["grid", "quali_pos", "age", "year", "round",
            "q1_gap", "q2_gap", "q3_gap", "lat", "lng", "alt",
            "drv_form5", "team_form5", "pitlane"]
CAT_COLS = ["team", "team_nat", "driver_nat", "country"]
TARGET = "podium"


def get_data_dir(local_dir="data/raw", url=DATA_URL, use_kaggle_fallback=True):
    """Return a folder that contains the CSV files.

    Order: (1) local folder if it already has the files, (2) download the zip from
    the public URL, (3) download from Kaggle with kagglehub (latest version).
    """
    if all(os.path.exists(os.path.join(local_dir, f"{t}.csv")) for t in TABLES):
        return local_dir
    try:
        print("downloading", url)
        with urllib.request.urlopen(url, timeout=60) as r:
            zipfile.ZipFile(io.BytesIO(r.read())).extractall(local_dir)
        return local_dir
    except Exception as e:          # noqa: BLE001
        if not use_kaggle_fallback:
            raise
        print("public URL failed:", e, "-> trying kagglehub")
        import kagglehub
        return kagglehub.dataset_download(KAGGLE_DATASET)


def load_tables(path):
    """Read the CSV tables; '\\N' marks a missing value in this dataset."""
    return {t: pd.read_csv(os.path.join(path, f"{t}.csv"), na_values=["\\N"]) for t in TABLES}


def _to_seconds(s):
    """'1:26.572' -> 86.572"""
    if pd.isna(s):
        return np.nan
    m, sec = str(s).split(":")
    return int(m) * 60 + float(sec)


def merge_tables(dfs):
    """Join the tables into one row per (race, driver) and create the label."""
    res = dfs["results"]
    rac = dfs["races"][["raceId", "year", "round", "circuitId", "date"]]
    drv = dfs["drivers"][["driverId", "dob", "nationality"]].rename(columns={"nationality": "driver_nat"})
    con = dfs["constructors"][["constructorId", "name", "nationality"]].rename(
        columns={"name": "team", "nationality": "team_nat"})
    cir = dfs["circuits"][["circuitId", "country", "lat", "lng", "alt"]]
    qua = dfs["qualifying"][["raceId", "driverId", "position", "q1", "q2", "q3"]].rename(
        columns={"position": "quali_pos"})

    df = (res[["raceId", "driverId", "constructorId", "grid", "positionOrder"]]
          .merge(rac, on="raceId", how="left")
          .merge(drv, on="driverId", how="left")
          .merge(con, on="constructorId", how="left")
          .merge(cir, on="circuitId", how="left")
          .merge(qua, on=["raceId", "driverId"], how="left"))
    assert len(df) == len(res), "join duplicated rows"

    df[TARGET] = (df["positionOrder"] <= 3).astype(int)        # label only
    df["age"] = (pd.to_datetime(df["date"]) - pd.to_datetime(df["dob"])).dt.days / 365.25
    for c in ["q1", "q2", "q3"]:
        df[c + "_s"] = df[c].map(_to_seconds)
    return df


def add_form_features(df, window=5):
    """Podium rate of the driver / team over the `window` PREVIOUS races (no leakage)."""
    dd = df.copy()
    dd["date_dt"] = pd.to_datetime(dd["date"])
    dd = dd.sort_values(["date_dt", "raceId"])
    dd["drv_form5"] = dd.groupby("driverId")[TARGET].transform(
        lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    team_race = (dd.groupby(["constructorId", "raceId", "date_dt"])[TARGET].mean()
                   .reset_index().sort_values(["date_dt", "raceId"]))
    team_race["team_form5"] = team_race.groupby("constructorId")[TARGET].transform(
        lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    # a few 1950s races list the same driver twice (shared cars): keep one value per key
    drv_form = dd[["raceId", "driverId", "drv_form5"]].drop_duplicates(["raceId", "driverId"])
    out = df.merge(drv_form, on=["raceId", "driverId"], how="left")
    out = out.merge(team_race[["constructorId", "raceId", "team_form5"]],
                    on=["constructorId", "raceId"], how="left")
    assert len(out) == len(df)
    return out


def build_analysis_table(dfs, first_year=2006, last_year=2024, fix_pitlane=True):
    """Full pre-race analysis table (2006-2024, Q1/Q2/Q3 knockout format)."""
    df = add_form_features(merge_tables(dfs))
    d = df[df["quali_pos"].notna() & df["year"].between(first_year, last_year)].copy()

    # qualifying gap to the fastest driver of the same race (seconds)
    for c in ["q1_s", "q2_s", "q3_s"]:
        d[c.replace("_s", "_gap")] = d[c] - d.groupby("raceId")[c].transform("min")

    # pit-lane start: grid = 0 would otherwise look better than pole position
    d["pitlane"] = (d["grid"] == 0).astype(int)
    d["grid_raw"] = d["grid"]
    if fix_pitlane:
        last = d.groupby("raceId")["grid"].transform("max")
        d.loc[d["grid"] == 0, "grid"] = last[d["grid"] == 0] + 1

    # recent form is missing only for the first race of a driver/team -> no podium yet
    d[FORM_COLS] = d[FORM_COLS].fillna(0.0)
    return d.reset_index(drop=True)


def temporal_split(d, train_end=2014, val_end=2017):
    """Chronological split: train <= 2014, validation 2015-2017, test >= 2018."""
    train = d[d["year"] <= train_end]
    val = d[(d["year"] > train_end) & (d["year"] <= val_end)]
    test = d[d["year"] > val_end]
    return train, val, test


def feature_set(name):
    """Named feature sets used in the ablation study."""
    sets = {
        "all": (NUM_COLS, CAT_COLS),
        "no_race_level": ([c for c in NUM_COLS if c not in RACE_LEVEL_NUM],
                          [c for c in CAT_COLS if c not in RACE_LEVEL_CAT]),
        "no_categorical": (NUM_COLS, []),
        "no_form": ([c for c in NUM_COLS if c not in FORM_COLS], CAT_COLS),
        "grid_quali_only": (["grid", "quali_pos"], []),
    }
    num, cat = sets[name]
    return list(num), list(cat)
