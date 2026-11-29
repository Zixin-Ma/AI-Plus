"""Conservative line search between a frozen deployed expert and a new C candidate."""
import copy
import json

import numpy as np

PREFIX = "blend_"
PARAMS = ("w1", "b1", "w2", "b2")


def strip(head):
    return {key: value for key, value in head.items() if not key.startswith(PREFIX)}


def snapshot(model, head):
    """A mixed parent carries one pure teacher forward for subsequent releases."""
    if "blend_meta" in head:
        return {key: value for key, value in head.items()
                if key.startswith(PREFIX) and key != "blend_share"}
    result = {"blend_meta": np.asarray(json.dumps(model.meta, sort_keys=True)),
              "blend_mean": model.mean.copy(), "blend_scale": model.scale.copy()}
    result.update({f"blend_model_{key}": model.params[key].copy() for key in PARAMS})
    result.update({f"blend_head_{key}": np.asarray(value).copy() for key, value in strip(head).items()})
    return result


def teacher(model, state):
    ref = copy.copy(model)
    ref.meta = json.loads(str(state["blend_meta"].item()))
    ref.mean, ref.scale = state["blend_mean"], state["blend_scale"]
    ref.params = {key: state[f"blend_model_{key}"] for key in PARAMS}
    prefix = "blend_head_"
    head = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
    if "blend_share" in head:
        raise ValueError("A release blend must contain exactly one pure teacher")
    return ref, head


class ErrorLine:
    """Solve the squared-error polynomial and protect supported weak cells."""
    def __init__(self, y, groups, reference, static):
        self.reference = reference[:, 0]
        self.error = self.reference-y
        _, group = np.unique(groups, return_inverse=True)
        cuts = np.unique(np.quantile(self.reference, [1/3, 2/3]))
        self.bins = group * (len(cuts)+1) + np.searchsorted(cuts, self.reference)
        self.count = np.bincount(self.bins)
        base = np.bincount(self.bins, weights=(static[:, 0]-y)**2)
        old = np.bincount(self.bins, weights=self.error**2)
        support = np.flatnonzero(self.count >= 48)
        if len(support):
            gain = (base[support]-old[support])/np.maximum(1.,base[support])
            count = max(1, (len(support)+2)//3)
            weak = support[np.argsort(gain, kind="stable")[:count]]
        else:
            weak = np.empty(0, dtype=int)
        self.weak = weak
        self.budget = np.maximum(.002*base[weak], .10*np.maximum(0.,base[weak]-old[weak]))

    def shares(self, candidate, mode):
        if mode in ("grid","guarded"):
            return (.125, .25, .50)
        direction = candidate[:, 0]-self.reference
        curvature = direction**2
        slope = self.error*direction
        total = curvature.sum()
        if total <= 1e-12:
            return ()
        best = min(.50, -float(slope.sum()/total))
        if mode == "cells" and len(self.weak):
            a = np.bincount(self.bins, weights=curvature, minlength=len(self.count))[self.weak]
            b = np.bincount(self.bins, weights=slope, minlength=len(self.count))[self.weak]
            active = a > 1e-10
            if np.any(active):
                a, b, budget = a[active], b[active], self.budget[active]
                crossing = (-b+np.sqrt(b*b+a*budget))/a
                best = min(best, float(crossing.min()))
        if best < .05:
            return ()
        return (best*.5, best) if best >= .10 else (best,)
