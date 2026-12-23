"""Pure calculations for the CShaper transition facts audit."""

from collections import Counter
from itertools import product

import numpy as np
import pandas as pd

from embryo4d.audit.eval_facts import DECIDED, post_frame_state, transition, window_state


FIVE = (*DECIDED, "unstable")
CHANGES = ("gain", "loss")
THREE = (*CHANGES, "other")
POST_OFFSETS = {"A": (1, 2), "B": (2, 3)}
RATIO_COLUMNS = ("prec_gain", "rec_gain", "f1_gain", "prec_loss", "rec_loss", "f1_loss", "false_transition_rate")


def device_frame_state(pairs: set[tuple[str, str]], a: str, b: str) -> str:
    return "yes" if (a, b) in pairs or (b, a) in pairs else "no"


def device_outcome(pre_pairs, post_pairs, mother, d1, d2, j) -> tuple[str, str]:
    pre = [device_frame_state(pairs, mother, j) for pairs in pre_pairs]
    post = [
        post_frame_state(device_frame_state(pairs, d1, j), device_frame_state(pairs, d2, j))
        for pairs in post_pairs
    ]
    return ",".join(pre) + "|" + ",".join(post), transition(window_state(*pre), window_state(*post))


def three_class(outcome: str) -> str | None:
    if outcome in CHANGES:
        return outcome
    return "other" if outcome in FIVE else None


def confusion_long(recorded5, device5) -> pd.DataFrame:
    counts = Counter(zip(recorded5, device5, strict=True))
    return pd.DataFrame(
        [(r, d, counts[r, d]) for r, d in product(FIVE, repeat=2)],
        columns=["recorded", "device", "n"],
    )


def confusion3_long(recorded5, device5) -> pd.DataFrame:
    counts = Counter()
    for (r, d), count in Counter(zip(recorded5, device5, strict=True)).items():
        counts[three_class(r), three_class(d)] += count
    return pd.DataFrame(
        [(r, d, counts[r, d]) for r, d in product(THREE, repeat=2)],
        columns=["recorded3", "device3", "n"],
    )


def ratio(numerator, denominator):
    return numerator / denominator if denominator else np.nan


def class_scores(recorded5, device5) -> dict:
    recorded, device = np.asarray(recorded5, dtype=str), np.asarray(device5, dtype=str)
    result = {}
    for outcome in CHANGES:
        is_rec, is_dev = recorded == outcome, device == outcome
        tp = int((is_rec & is_dev).sum())
        n_rec, n_dev = int(is_rec.sum()), int(is_dev.sum())
        result.update({
            f"n_rec_{outcome}": n_rec, f"n_dev_{outcome}": n_dev, f"tp_{outcome}": tp,
            f"prec_{outcome}": ratio(tp, n_dev), f"rec_{outcome}": ratio(tp, n_rec),
            f"f1_{outcome}": ratio(2 * tp, n_rec + n_dev),
        })
    same = np.isin(recorded, ("same_yes", "same_no"))
    unstable = recorded == "unstable"
    dev_change = np.isin(device, CHANGES)
    n_same, n_false = int(same.sum()), int((same & dev_change).sum())
    return dict(
        result, n_rec_same=n_same, n_false_transition=n_false,
        false_transition_rate=ratio(n_false, n_same), n_rec_unstable=int(unstable.sum()),
        n_unstable_to_change=int((unstable & dev_change).sum()),
    )


def range_flags(birth_frame, post_window, init_frame, f50) -> dict:
    after_init = birth_frame - 2 >= init_frame
    post_end = birth_frame + POST_OFFSETS[post_window][-1]
    return dict(in_f50=after_init and post_end <= f50, in_f50p3=after_init and post_end <= f50 + 3)


def label_class(label: int, cell: str, names: dict[int, str]) -> tuple[str, str | None]:
    if label == 0:
        return "background", None
    name = names.get(label)
    if name is None:
        return "unnamed", None
    return ("own" if name == cell else "other"), name


def lookup_support(rows: pd.DataFrame) -> pd.Series:
    """Count distinct other embryos with a five-class outcome in this slice."""
    key = ["mother", "j"]
    voting_key = [*key, "embryo"]
    eligible = rows["recorded_outcome"].isin(FIVE).astype(int)
    own_vote = eligible.groupby([rows[c] for c in voting_key], sort=False).transform("max")
    votes_once = own_vote.mask(rows.duplicated(voting_key), 0)
    totals = votes_once.groupby([rows[c] for c in key], sort=False).transform("sum")
    return (totals - own_vote).rename("n_train")
