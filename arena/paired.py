"""Summaries of ordered two-game blocks with the same opening and swapped seats."""

from collections import Counter
from math import exp, log, log1p
from random import Random
from statistics import mean

THRESHOLD = 80
MARGINS = (0.48, 0.50)


class Evidence:
    """A prespecified mixture for bounded pair scores. Update only after both games."""

    def __init__(self):
        self.n = 0
        self.logs = {m: [log(0.5), log(0.25), log(0.25)] for m in MARGINS}
        self.crossings = {}

    def add(self, score):
        if score not in (0, 0.25, 0.5, 0.75, 1):
            raise ValueError("Invalid pair score")
        self.n += 1
        for m, terms in self.logs.items():
            delta = score - m
            terms[0] += 0.05 * delta - 0.05**2 / 8
            terms[1] += log1p(0.4 * delta)
            terms[2] += log1p(1.8 * delta)
            if self.log_value(m) >= log(THRESHOLD):
                self.crossings.setdefault(m, self.n)

    def log_value(self, m):
        terms = self.logs[m]
        largest = max(terms)
        return largest + log(sum(exp(v - largest) for v in terms))


def interval(scores, seed):
    """Descriptive only. Resample whole pairs and preserve the two-seat covariance."""
    rng = Random(seed)
    estimates = sorted(
        sum(rng.choices(scores, k=len(scores))) / len(scores) for _ in range(20000)
    )
    return [estimates[499], estimates[19499]]


def score_pair(index, games, order):
    if (
        len(games) != 2
        or [g["candidate"] for g in games] != order
        or sorted(order) != [0, 1]
    ):
        raise ValueError("Missing game or wrong seat order")
    if games[0]["opening"] != games[1]["opening"]:
        raise ValueError("Unmatched opening")
    scores = []
    for game in games:
        if game["index"] != index or game["winner"] not in (0, 1, None):
            raise ValueError("Unknown result or out-of-order pair")
        scores.append(
            0.5 if game["winner"] is None else int(game["candidate"] == game["winner"])
        )
    return mean(scores)


def summarize(records, plan, invalid=False):
    counts = [Counter(), Counter()]
    openings, histories = set(), Counter()
    identical_pairs = 0
    faults = Counter()
    latency = [[], []]
    scores = []
    test = Evidence()
    for i, games in enumerate(records):
        if i >= len(plan["order"]):
            raise ValueError("Pair exceeds planned limit")
        if (
            plan["confirm"]
            and "pairs" in plan
            and (0.5 if plan["superiority"] else 0.48) in test.crossings
        ):
            raise ValueError("Series continued beyond the planned stopping point")
        score = score_pair(i, games, plan["order"][i])
        openings.add(tuple(games[0]["opening"]))
        complete = [
            tuple(" ".join(move.split()) for move in game["history"])
            for game in games
            if not game["fault"]
        ]
        histories.update(complete)
        identical_pairs += len(complete) == 2 and complete[0] == complete[1]
        scores.append(score)
        test.add(score)
        for game in games:
            seat = game["candidate"]
            result = (
                "draw"
                if game["winner"] is None
                else ("win" if game["winner"] == seat else "loss")
            )
            counts[seat][result] += 1
            if game["fault"]:
                who = "candidate" if game["fault"]["seat"] == seat else "baseline"
                faults[who + "_" + game["fault"]["reason"]] += 1
            for call in game["calls"]:
                if "ended" in call:
                    latency[int(call["seat"] == seat)].append(
                        (call["ended"] - call["started"]) / 1e6
                    )
    if not scores:
        raise ValueError("No complete pairs")

    def times(data):
        if not data:
            return None
        data = sorted(data)
        return dict(
            n=len(data),
            p50=data[(len(data) - 1) // 2],
            p95=data[(len(data) * 95 - 1) // 100],
            maximum=data[-1],
        )

    if (
        "pairs" in plan
        and len(scores) != plan["pairs"]
        and not (
            plan["confirm"] and (0.5 if plan["superiority"] else 0.48) in test.crossings
        )
    ):
        raise ValueError("Premature end of series")
    confirmed = plan["confirm"] and not faults and not invalid
    crossings = test.crossings if confirmed else {}
    if not plan.get("superiority", False):
        crossings = {key: n for key, n in crossings.items() if key == 0.48}
    if invalid or (faults and plan["confirm"]):
        status = "invalid"
    elif not confirmed:
        status = "exploratory"
    elif 0.5 in crossings:
        status = "superior"
    elif 0.48 in crossings:
        status = "noninferior"
    else:
        status = "insufficient"
    return dict(
        pairs=len(scores),
        distinct_openings=len(openings),
        complete_games=histories.total(),
        distinct_games=len(histories),
        repeated_games=histories.total() - len(histories),
        identical_pairs=identical_pairs,
        sweeps=scores.count(1),
        scores=Counter(scores),
        average=mean(scores),
        black=counts[0],
        white=counts[1],
        faults=faults,
        baseline_ms=times(latency[0]),
        candidate_ms=times(latency[1]),
        descriptive_interval=None
        if plan["confirm"]
        else interval(scores, plan["seed"]),
        status=status,
        crossings=crossings,
        log_e={m: test.log_value(m) for m in MARGINS},
    )
