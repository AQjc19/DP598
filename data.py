"""Datasets, train/holdout/test/reference splits, and the feature encoding used for distances."""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

N_TRAIN, N_HOLDOUT, N_TEST, N_CALIB = 5000, 5000, 10000, 5000


@dataclass
class Dataset:
    name: str
    url: str
    num: list
    cat: list
    target: str
    positive: str
    int_cols: list = field(default_factory=list)

    @property
    def cols(self):
        return self.num + self.cat


ADULT_COLS = ["age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
              "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
              "hours_per_week", "native_country", "income"]
ADULT = Dataset(
    name="adult",
    url="https://raw.githubusercontent.com/jbrownlee/Datasets/master/adult-all.csv",
    num=["age", "fnlwgt", "education_num", "capital_gain", "capital_loss", "hours_per_week"],
    cat=["workclass", "education", "marital_status", "occupation", "relationship", "race",
         "sex", "native_country", "income"],
    target="income", positive=">50K",
    int_cols=["age", "fnlwgt", "education_num", "capital_gain", "capital_loss", "hours_per_week"],
)

# UCI Bank Marketing (bank-additional-full). `duration` is dropped: it is only known after
# the call it describes, so it is normally excluded from prediction tasks.
BANK = Dataset(
    name="bank",
    url="https://raw.githubusercontent.com/selva86/datasets/master/bank-full.csv",
    num=["age", "campaign", "pdays", "previous", "emp.var.rate", "cons.price.idx",
         "cons.conf.idx", "euribor3m", "nr.employed"],
    cat=["job", "marital", "education", "default", "housing", "loan", "contact", "month",
         "day_of_week", "poutcome", "y"],
    target="y", positive="yes",
    int_cols=["age", "campaign", "pdays", "previous"],
)

DATASETS = {d.name: d for d in (ADULT, BANK)}


def load(ds, path=None):
    if ds.name == "adult":
        df = pd.read_csv(path or ds.url, header=None, names=ADULT_COLS, na_values="?",
                         skipinitialspace=True).dropna()
        df["income"] = df["income"].str.replace(".", "", regex=False)
    else:
        df = pd.read_csv(path or ds.url, sep=";").drop(columns="duration")
    df = df[ds.cols].reset_index(drop=True)
    df[ds.num] = df[ds.num].astype(float)
    df[ds.cat] = df[ds.cat].astype(str)
    return df


def split(df, seed):
    """Disjoint training / holdout / test / calibration / reference sets for one seed."""
    perm = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    cuts = np.cumsum([N_TRAIN, N_HOLDOUT, N_TEST, N_CALIB])
    parts = np.split(perm, cuts)
    names = ["train", "holdout", "test", "calib", "ref"]
    return {n: p.reset_index(drop=True) for n, p in zip(names, parts)}


class Encoder:
    """Standardize numerics and one-hot categoricals, fit on real training data only.

    One-hot columns are scaled by 1/sqrt(2) so that a mismatch in one categorical
    feature adds exactly 1 to the squared Euclidean distance.
    """

    def __init__(self, ds):
        self.ds = ds

    def fit(self, df):
        self.mu, self.sd = df[self.ds.num].mean(), df[self.ds.num].std().replace(0, 1)
        self.levels = {c: sorted(df[c].unique()) for c in self.ds.cat}
        return self

    def transform(self, df):
        parts = [((df[self.ds.num] - self.mu) / self.sd).to_numpy()]
        for c in self.ds.cat:
            parts.append((df[c].to_numpy()[:, None] == np.array(self.levels[c])[None, :])
                         .astype(float) / np.sqrt(2))
        return np.hstack(parts)
