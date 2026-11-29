"""Remaining-life calibration using operating orders, band-energy ranks and impact support."""
from functools import lru_cache
import json
import math

import numpy as np


@lru_cache(maxsize=8)
def _feature_map(rows, dimensions):
    """Recreate the fixed NumPy PCG64 map used by both train and predict."""
    rng = np.random.default_rng(2027)
    rng.choice(rows, min(1536, rows), replace=False)
    return (rng.normal(0., 1.6 / np.sqrt(dimensions), (dimensions, 64)),
            rng.uniform(-np.pi, np.pi, 64))


def feature_map(state):
    if "projection" in state:
        return state["projection"], state["phase"]
    return _feature_map(int(state["map_rows"]), len(state["center"]))


def _design(x, state):
    log_features = np.sign(x) * np.log1p(abs(x))
    normalized = np.clip((log_features - state["center"]) / state["scale"], -6, 6)
    projection, phase = feature_map(state)
    waves = np.cos(normalized @ projection + phase)
    return np.column_stack((np.ones(len(x)), normalized, waves))


def _amplitude(x, rms_columns):
    peak_channel = np.max(x[:, rms_columns], axis=1)
    return np.log(np.maximum(peak_channel, 1e-8))


def fit(model, x, y, index):
    """Fit once on released training pairs after the caller continues the parent MLP."""
    rng = np.random.default_rng(2027)
    subset = rng.choice(len(y), min(1536, len(y)), replace=False)
    sample = x[subset]
    log_sample = np.sign(sample) * np.log1p(abs(sample))
    low, high = np.percentile(log_sample, [25, 75], axis=0)
    rms_columns = np.array([i for i, path in enumerate(model.meta["paths"])
                            if json.loads(path)[-1][1] == "rms"], dtype=np.int64)
    if len(rms_columns) != 2:
        raise ValueError("B projection requires horizontal and vertical RMS")
    amplitude = _amplitude(x, rms_columns)
    state = {
        "center": np.median(log_sample, axis=0),
        "scale": np.maximum(high - low, np.maximum(.05 * log_sample.std(axis=0), 1e-6)),
        "map_rows": np.asarray(len(y), dtype=np.int64),
        "rms_columns": rms_columns,
        "amplitude_bounds": np.quantile(amplitude, [.75, .99]),
        "prior": np.asarray(np.mean(np.sqrt(np.maximum(y, 0))) ** 2)
    }
    design = _design(sample, state)
    gram = design.T @ design
    gram.flat[::len(gram) + 1] += len(sample) * .008
    residual = y[subset] - model.predict(sample)
    state["coef"] = np.linalg.solve(gram, design.T @ residual)
    freq_cols = np.array([i for i, path in enumerate(model.meta["paths"])
                          if json.loads(path)[-1][1] == "dominant_freq"],dtype=int)
    if len(freq_cols) == 2:
        evidence = order_evidence(x, freq_cols)
        state.update(order_prior(x, y, freq_cols, evidence))
        base_predictions = None
        # Calibrating a directional tail correction requires source support
        # near both ends of life. Early-only releases keep the original prior.
        late_fraction=np.mean(y <= .02*np.quantile(y,.9))
        coverage=min(1.,late_fraction/.025)
        if coverage>0:
            base_predictions = model.predict(x)
            state.update(tail_state(x, y, base_predictions, state, .60))
            state["tail_threshold"] *= .70
            state["tail_coverage"]=np.asarray(coverage)
        # For the three specified XJTU regimes the bearing-load life formula
        # (P**-3 / rpm) increases with shaft speed as radial load decreases.
        state["order_means"] = np.sort(state["order_means"])
        _lifetime_curve(model, x, y, state, evidence, base_predictions)
        _calibrate_by_run(model, state, x, y, evidence)
    return state



def fit_candidates(model, x, y, index):
    """Retain the existing expert and offer one bounded calibration when supported."""
    ordinary = fit(model, x, y, index)
    calibrated = _fit_cohort_calibration(model, ordinary, x, y)
    candidates = {"bearing": ordinary}
    if calibrated is not None:
        candidates["conditional"] = calibrated
    return candidates


def _ordered_runs(y):
    if len(y) < 32:
        return []
    step = np.diff(y)
    if np.mean(step >= 0.) > .14:
        return []
    edges = np.r_[0, np.flatnonzero(step > 0.) + 1, len(y)]
    runs = [slice(a, b) for a, b in zip(edges[:-1], edges[1:]) if b-a >= 10]
    if 3 <= len(runs) <= 80 and sum(s.stop-s.start for s in runs) >= .85*len(y):
        return runs
    return []


def _observed_failures(y, runs):
    return [s for s in runs if abs(y[s.stop-1]) <= 1e-8 and np.ptp(y[s]) > 0.]


def _fit_cohort_calibration(model, head, x, y):
    if "curve_bands" not in head:
        return None
    runs = _ordered_runs(y)
    if len(runs) < 4:
        return None
    required = max(3, math.ceil(2*len(runs)/3))
    if np.mean([y[s.stop-1] <= max(1., .10*np.max(y[s])) for s in runs]) < 2./3.:
        return None

    # Learn the lifetime partition on released runs, never from a test identifier.
    lengths = np.array([np.max(y[s]) for s in runs])
    ranks = np.argsort(lengths)
    gaps = np.diff(np.log1p(lengths[ranks]))
    split = 1 + max(range(1, len(runs)-2), key=gaps.__getitem__)
    short = [runs[i] for i in ranks[:split]]
    long = [runs[i] for i in ranks[split:]]
    evidence = order_evidence(x, head["order_cols"])
    fast = evidence[:, 2]
    run_support = np.array([fast[s].mean() for s in runs])
    separation = np.median(run_support[ranks[split:]]) - np.median(run_support[ranks[:split]])
    within_run_variance = np.median([np.var(fast[s]) for s in runs])
    if separation <= 0. or separation**2 <= within_run_variance:
        return None

    current = predict(model, head, x, evidence=evidence)
    bound = max(1., np.median(abs(y-current)))
    complete = len(_observed_failures(y, runs)) >= required
    if complete:
        target = np.median([np.mean(y[s]) for s in short])
        span = np.median([np.mean(y[s]) for s in long]) - target
        reliability = separation**2/(separation**2 + within_run_variance + 1e-12)
        strength = min(.6, .667*reliability)
        bound = max(bound, .5*span)
        low_gate, high_gate = 1.-fast, fast
    else:
        # With censored endpoints, change only low-confidence short-life readings.
        target = np.median([np.median(y[s]) for s in short])
        strength = .85
        power = _fast_probability(evidence)
        low_gate = np.clip(1.-3.*power, 0., 1.)
        high_gate = np.maximum(0., power-1./3.)
    reduction = low_gate*np.minimum(0., target-current)
    rescue = -np.mean(reduction)/max(np.mean(high_gate), .1)
    return {**head, "cohort_calibration": np.array([target, rescue, bound, strength]),
            "cohort_complete": np.asarray(complete)}


def _fast_probability(evidence):
    votes = np.exp(7.*(evidence-evidence.max(1, keepdims=True)))
    return votes[:, 2]/votes.sum(1)



def _calibrate_by_run(model, state, x, y, evidence):
    """Calibrate low-energy ranks only after several observed failure endpoints."""
    if len(y) < 32 or "curve_bands" not in state:
        return
    runs = _ordered_runs(y)
    if not runs:
        return
    required = max(3, math.ceil(2*len(runs)/3))
    near_failure = [s for s in runs if y[s.stop-1] <= max(1., .10*np.max(y[s]))]
    if len(near_failure) < required:
        return
    observed = _observed_failures(y, runs)
    mature = len(observed) >= required

    # Each trajectory contributes one signed mean residual. A robust upper quantile
    # retains long-lived units' influence without an unrestricted change of lifetime prior.
    error = y - predict(model, state, x, evidence=evidence)
    run_errors = [np.mean(error[s]) for s in runs]
    bound = np.median(abs(error))
    change = np.clip(np.quantile(run_errors, .75), -bound, bound)
    state["coef"][0] += (.5 if mature else 1.) * change
    if not mature:
        _adjust_lifetime_priors(model, state, x, y, runs, complete=False, evidence=evidence)
        return

    # Preserve the condition-specific median and high-energy damage landmarks.
    # Re-estimate the quiet half's distances from that median within each complete run.
    energy = np.log(np.maximum(x[:, state["curve_bands"][:2]], 1e-12)).mean(1)
    prob = np.exp(7.*(evidence-evidence.max(1, keepdims=True)))
    prob /= prob.sum(1, keepdims=True)
    levels = np.linspace(.025, .975, 13)[:7]
    shapes = np.stack([np.quantile(energy[s], levels) for s in observed])
    offsets = shapes-shapes[:, -1:]
    votes = np.stack([prob[s].mean(0)*math.sqrt(s.stop-s.start) for s in observed])
    cuts = state["curve_cuts"]
    for condition in range(len(cuts)):
        typical = np.average(offsets, axis=0, weights=votes[:, condition])
        target = cuts[condition, 6] + typical
        cuts[condition, :6] += .75*(target[:6]-cuts[condition, :6])
    _adjust_lifetime_priors(model, state, x, y, runs, complete=True, evidence=evidence)


def _adjust_lifetime_priors(model, state, x, y, runs, complete, evidence):
    """Calibrate the three load-conditioned priors once per release."""
    source_intercept = float(state["coef"][0])
    source_means = state["order_means"].copy()
    if complete:
        ids = np.linspace(0, len(y)-1, min(1800, len(y)), dtype=int)
        rows = x[ids]
        row_evidence = evidence[ids]
        prior_prediction = predict(model, state, rows, evidence=row_evidence)
        residual = y[ids] - prior_prediction
        # A small perturbation also captures saturation of the existing tail guards.
        sensitivity = np.empty((len(ids), 3))
        for condition in range(3):
            shifted = source_means.copy()
            shifted[condition] += 4.
            probe = {**state, "order_means": shifted}
            sensitivity[:, condition] = (predict(model, probe, rows, evidence=row_evidence)-prior_prediction)/4.

        weights = np.zeros(len(ids))
        for run in runs:
            selected = (ids >= run.start) & (ids < run.stop)
            count = np.count_nonzero(selected)
            if count:
                weights[selected] = 1./count
        weights /= max(weights.mean(), 1e-8)
        gram = sensitivity.T @ (weights[:, None]*sensitivity)
        gram.flat[::4] += .015*len(ids)
        direction = np.linalg.solve(gram, sensitivity.T @ (weights*residual))
        # Preserve the mean first-order change under the released-window distribution.
        marginal = sensitivity.mean(0)
        normal = np.linalg.solve(gram, marginal)
        direction -= normal * (marginal @ direction) / max(marginal @ normal, 1e-12)
        radius = 2.*max(np.median(abs(residual)), 1.)
        direction *= min(1., radius/max(np.max(abs(direction)), 1e-8))
        state["order_means"] = np.maximum(source_means + 1.3*direction, 0.)

    error = y - predict(model, state, x, evidence=evidence)
    bias = np.median([np.mean(error[s]) for s in runs])
    limit = np.median(abs(error))
    state["coef"][0] += (.65 if complete else .35)*np.clip(bias, -limit, limit)

    # The calibration is supported by two-axis acceleration and high-band energy.
    # Beyond their measured range the stored V8 parameters serve the request.
    columns = np.r_[state["rms_columns"], state["curve_bands"][2:]]
    state["energy_columns"] = columns
    state["energy_bounds"] = np.quantile(x[:, columns], [.005, .995], axis=0)
    state["source_intercept"] = np.asarray(source_intercept)
    state["source_order_means"] = source_means


def _source_parameters(state):
    coef = state["coef"].copy()
    coef[0] = state["source_intercept"]
    return {**state, "coef": coef, "order_means": state["source_order_means"]}


def corrected(model, state, x):
    return np.maximum(0, model.predict(x) + .85 * (_design(x, state) @ state["coef"]))


def _predict_one(model, head, x, base):
    # The host streams one row per request. Skip building a full design matrix for a scalar.
    row = x[0]
    z = np.clip((np.sign(row) * np.log1p(abs(row)) - head["center"]) / head["scale"], -6, 6)
    projection, phase = feature_map(head)
    waves = np.cos(z @ projection + phase)
    coef = head["coef"]
    cut = len(row) + 1
    residual = coef[0] + z @ coef[1:cut] + waves @ coef[cut:]
    base=base[0]
    estimate = max(0., base + .85 * residual)
    a, b = head["rms_columns"]
    intensity = math.log(max(row[a], row[b], 1e-8))
    low, high = head["amplitude_bounds"]
    weight = .60 * (1 - min(1., max(0., (intensity-low) / max(high-low, 1e-9))))
    prediction=(1-weight)*estimate+weight*head["prior"]
    if "order_cols" in head:
        a,b=head["order_cols"]
        w0,w1,w2=_pair_weights(float(row[a]),float(row[b]))
        m0,m1,m2=head["order_means"]
        prior=w0*m0+w1*m1+w2*m2
        prediction += (.5/.60)*weight*(prior-head["prior"])
    if "tail_cut" in head and base>head["tail_cut"] and prediction<base:
        high=min(1.,(base-head["tail_cut"])/head["tail_range"])
        distance=np.min(np.mean((z-head["tail_center"])**2*head["tail_prec"],axis=1))
        low,upper=head["tail_threshold"]
        familiar=1-min(1.,max(0.,(distance-low)/max(upper-low,1e-9)))
        prediction+=head["tail_coverage"]*high*familiar*(base-prediction)
    return np.array([max(0.,prediction)])


def _legacy_prediction(model, head, x, base, evidence=None):
    if len(x) == 1:
        return _predict_one(model, head, x, base)
    estimate=np.maximum(0.,base+.85*(_design(x,head)@head["coef"]))
    low, high = head["amplitude_bounds"]
    intensity = _amplitude(x, head["rms_columns"])
    # Extreme acceleration should retain the signal-driven prediction even on unusual bearings.
    prior_weight = .60 * (1 - np.clip((intensity - low) / max(high - low, 1e-9), 0, 1))
    prediction = (1-prior_weight)*estimate + prior_weight*head["prior"]
    if "order_cols" in head:
        prediction += (.5/.60)*prior_weight*(order_predict(x,head,evidence)-head["prior"])
    if "tail_cut" in head:
        mask=(base>head["tail_cut"]) & (prediction<base)
        if mask.any():
            high=np.clip((base[mask]-head["tail_cut"])/head["tail_range"],0,1)
            prediction[mask]+=head["tail_coverage"]*high*familiarity(x[mask],head)*(base[mask]-prediction[mask])
    return np.maximum(0.,prediction)


def order_evidence(x, columns):
    """Compatibility of spectral peaks with shaft and rolling-element orders."""
    peaks=x[:, columns]
    speeds=np.array([35.,37.5,40.])
    ratio=7.92/34.55  # LDK UER204 ball and pitch diameters in mm
    orders=np.array([1.,4*(1-ratio),4*(1+ratio),.5*(1-ratio**2)/ratio])
    nominal=speeds[:,None]*orders
    harmonic=np.rint(peaks[:,:,None,None]/nominal)
    error=peaks[:,:,None,None]-harmonic*nominal
    width=np.maximum(1.7, .0025*peaks[:,:,None,None])
    agreement=np.exp(-.5*(error/width)**2-.04*harmonic)*(harmonic>=1)
    return agreement.max(3).mean(1)


def order_prior(x, y, columns, evidence=None):
    if evidence is None:
        evidence=order_evidence(x, columns)
    votes=np.exp(7.*(evidence-evidence.max(1,keepdims=True)))
    probabilities=votes/votes.sum(1,keepdims=True)
    roots=np.sqrt(np.maximum(y,0.))
    winner=evidence.argmax(1)
    hard=np.array([(roots[winner==j].sum()+20*roots.mean())/(np.sum(winner==j)+20) for j in range(3)])
    coverage=min(1.,np.mean(y <= .02*np.quantile(y,.9))/.025)
    penalty=.015*len(y)
    gram=probabilities.T@probabilities+penalty*np.eye(3)
    means=np.maximum(0.,np.linalg.solve(gram,probabilities.T@roots+penalty*roots.mean()))
    return {"order_means":coverage*means**2+(1-coverage)*hard**2, "order_cols":np.asarray(columns)}


def order_predict(x, state, evidence=None):
    if evidence is None:
        evidence = order_evidence(x,state["order_cols"])
    votes=np.exp(7.*(evidence-evidence.max(1,keepdims=True)))
    return votes @ state["order_means"] / votes.sum(1)


@lru_cache(maxsize=2048)
def _single_evidence(peak):
    return order_evidence(np.array([[peak]]),[0])[0]


@lru_cache(maxsize=4096)
def _pair_weights(first, second):
    weights=np.exp(3.5*(_single_evidence(first)+_single_evidence(second)))
    return tuple(weights/weights.sum())


def tail_state(x, y, pred, state, quantile=.65):
    """Compact support estimate for long-life corrections using high predicted-life data."""
    start=np.quantile(pred,quantile)
    mask=pred>=start
    points=x[mask]
    if len(points)>1536:
        points=points[np.random.default_rng(107).choice(len(points),1536,replace=False)]
    z=np.clip((np.sign(points)*np.log1p(abs(points))-state["center"])/state["scale"],-6,6)
    rng=np.random.default_rng(110)
    centers=z[rng.choice(len(z),min(8,len(z)),replace=False)].copy()
    for _ in range(6):
        ids=((z[:,None]-centers)**2).sum(2).argmin(1)
        for i in range(len(centers)):
            sample=z[ids==i]
            if len(sample):centers[i]=sample.mean(0)
    variances=[]
    for i in range(len(centers)):
        sample=z[ids==i]
        var=sample.var(0) if len(sample)>=4 else z.var(0)
        variances.append(np.clip(var+.05*z.var(0)+.008,.008,None))
    precision=1/np.stack(variances)
    delta=((z[:,None]-centers)**2*precision).mean(2).min(1)
    return dict(tail_cut=np.asarray(start),tail_range=np.asarray(max(1.,y.std()*.40)),
                tail_center=centers,tail_prec=precision,
                tail_threshold=np.quantile(delta,[.90,.99]))


def familiarity(x, state):
    z=np.clip((np.sign(x)*np.log1p(abs(x))-state["center"])/state["scale"],-6,6)
    d=((z[:,None]-state["tail_center"])**2*state["tail_prec"]).mean(2).min(1)
    low,high=state["tail_threshold"]
    return 1.-np.clip((d-low)/max(high-low,1e-9),0,1)

def _lifetime_curve(model, x, y, state, evidence, base_predictions):
    """Learn low-band energy ranks separately for the three mechanical conditions."""
    paths = [json.loads(path)[-1][1] for path in model.meta["paths"]]
    bands = np.array([i for feature in ("band1_energy_0_2k", "band3_energy_6k_12k")
                      for i, name in enumerate(paths) if name == feature], dtype=int)
    if len(bands) != 4:
        return
    weights = np.exp(7. * (evidence - evidence.max(1, keepdims=True)))
    weights /= weights.sum(1, keepdims=True)
    weights += 1e-6
    levels = np.linspace(.025, .975, 13)
    log_bands = np.log(np.maximum(x[:, bands], 1e-12))
    low = log_bands[:, :2].mean(1)
    low_order = np.argsort(low)
    life_order = np.argsort(y)
    cuts, short, spans = [], [], []
    for condition in weights.T:
        mass = np.cumsum(condition[low_order])
        cuts.append(np.interp(levels * mass[-1], mass, low[low_order]))
        life_mass = np.cumsum(condition[life_order])
        q25, q50 = np.interp(np.array([.25, .5])*life_mass[-1], life_mass, y[life_order])
        short.append(q25)
        spans.append(2. * q50)
    # The stronger population adjustment needs enough labelled end-of-life examples.
    near_failure = int(np.count_nonzero(y <= .02 * np.quantile(y, .9)))
    mature = near_failure >= .05*len(y)
    if not mature and near_failure >= max(12, .025*len(y)):
        # On a sparse release, several distinct observed terminal signatures
        # supply endpoint evidence that a short, censored prefix cannot provide.
        terminal = x[y == 0., :][:, bands]
        mature = len(terminal) >= 3 and len(np.unique(terminal, axis=0)) >= 3
    state.update(curve_bands=bands, curve_cuts=np.asarray(cuts), curve_short=np.sort(short),
                 curve_spans=np.sort(spans), curve_mature=np.asarray(mature),
                 curve_impact=np.quantile(log_bands[:, 2:].mean(1), [.20,.75]))
    if mature:
        state["curve_base_cut"] = np.asarray(np.median(base_predictions))
        state["curve_base_width"] = np.asarray(max(1., .5 * y.std()))


_CURVE_SURVIVAL = np.linspace(.975, .025, 13)


def _rank_adjust(old, base, ranked, short, slow, fast, impact, state):
    diff = ranked - old
    if not state["curve_mature"]:
        return old + fast**2*diff + .4*slow**2*np.minimum(0., short-old)
    # Source life ranks apply to low-impact observations. Strong impulses
    # can indicate acute damage as well as a different vibration scale.
    lower, upper = state["curve_impact"]
    gate = 1. - np.clip((impact-lower) / max(upper-lower, 1e-8), 0., 1.)
    high = np.clip((base-state["curve_base_cut"]) / state["curve_base_width"], 0., 1.)
    delta = fast*np.maximum(diff, 0.) + (1.-high)*np.minimum(diff, 0.)
    delta += .5*(1.-fast)*(1.-high)*np.minimum(0., short-old)
    return old + .7*gate*delta



def predict(model, state, x, *, evidence=None):
    # Geometry depends only on the readings and column positions. The ordinary
    # prediction, survival curve and cohort adjustment share the same evidence.
    if evidence is None and len(x) > 1 and "order_cols" in state:
        evidence = order_evidence(x, state["order_cols"])
    outside = None
    if "energy_columns" in state:
        values = x[:, state["energy_columns"]]
        low, high = state["energy_bounds"]
        outside = np.count_nonzero((values < low) | (values > high), axis=1) >= 2
    current = _predict_with_source_support(model, state, x, outside, evidence)
    params = state.get("cohort_calibration")
    if params is None:
        return current
    if outside is None or not np.any(outside):
        return _predict_cohort(state, params, x, current, evidence)
    if not np.all(outside):
        selected = ~outside
        kept_evidence = evidence[selected] if evidence is not None else None
        current[selected] = _predict_cohort(state, params, x[selected], current[selected], kept_evidence)
    return current


def _predict_cohort(state, params, x, current, evidence=None):
    if evidence is None:
        evidence = order_evidence(x, state["order_cols"])
    if state["cohort_complete"]:
        high_gate = evidence[:, 2]
        low_gate = 1.-high_gate
    else:
        power = _fast_probability(evidence)
        low_gate = np.clip(1.-3.*power, 0., 1.)
        high_gate = np.maximum(0., power-1./3.)
    return _apply_cohort_calibration(params, current, low_gate, high_gate)


def _apply_cohort_calibration(params, prediction, low_gate, high_gate):
    target, rescue, bound, strength = params
    change = low_gate*np.minimum(0., target-prediction) + rescue*high_gate
    return np.maximum(0., prediction + strength*np.clip(change, -bound, bound))



def _predict_with_source_support(model, state, x, outside, evidence=None):
    if outside is None or not np.any(outside):
        return _head_prediction(model, state, x, evidence)
    original = _source_parameters(state)
    if np.all(outside):
        return _head_prediction(model, original, x, evidence)
    result = np.empty(len(x))
    out_evidence = evidence[outside] if evidence is not None else None
    in_evidence = evidence[~outside] if evidence is not None else None
    result[outside] = _head_prediction(model, original, x[outside], out_evidence)
    result[~outside] = _head_prediction(model, state, x[~outside], in_evidence)
    return result


def _head_prediction(model, state, x, evidence=None):
    base = model.predict(x)
    old = _legacy_prediction(model, state, x, base, evidence)
    if "curve_bands" not in state:
        return old
    if len(x) == 1:
        row = x[0]
        a,b,c,d = state["curve_bands"]
        low = .5*(math.log(max(row[a],1e-12)) + math.log(max(row[b],1e-12)))
        high = .5*(math.log(max(row[c],1e-12)) + math.log(max(row[d],1e-12)))
        f0,f1 = state["order_cols"]
        probs = _pair_weights(float(row[f0]),float(row[f1]))
        predicted = 0.
        for weight, cuts, span in zip(probs,state["curve_cuts"],state["curve_spans"]):
            predicted += weight*span*np.interp(low, cuts, _CURVE_SURVIVAL)
        short = sum(prob*value for prob,value in zip(probs,state["curve_short"]))
        previous = old[0]
        diff = predicted - previous
        if not state["curve_mature"]:
            return np.asarray([previous + probs[2]**2*diff + .4*probs[0]**2*min(0., short-previous)])
        lower,upper = state["curve_impact"]
        coverage = 1. - min(1.,max(0.,(high-lower)/max(upper-lower, 1e-8)))
        base_strength = min(1.,max(0.,(base[0]-state["curve_base_cut"])/state["curve_base_width"]))
        drop = (1.-base_strength)*(min(diff,0.)+.5*(1.-probs[2])*min(0.,short-previous))
        return np.asarray([previous + .7*coverage*(probs[2]*max(diff,0.)+drop)])
    log_bands = np.log(np.maximum(x[:,state["curve_bands"]],1e-12))
    low, high = log_bands[:,:2].mean(1),log_bands[:,2:].mean(1)
    if evidence is None:
        evidence = order_evidence(x,state["order_cols"])
    weights = np.exp(7.*(evidence-evidence.max(1,keepdims=True)))
    weights /= weights.sum(1,keepdims=True)
    ranks = np.stack([np.interp(low,cuts,_CURVE_SURVIVAL) for cuts in state["curve_cuts"]],axis=1)
    predictions = (weights*ranks) @ state["curve_spans"]
    return _rank_adjust(old,base,predictions,weights@state["curve_short"],
                        weights[:,0],weights[:,2],high,state)

# Four characteristic frequencies for each of the three shaft speeds.
_BALL_RATIO = 7.92 / 34.55
_NOMINAL_ORDERS = tuple(
    tuple(speed*order for order in (1., 4.*(1.-_BALL_RATIO), 4.*(1.+_BALL_RATIO),
                                    .5*(1.-_BALL_RATIO**2)/_BALL_RATIO))
    for speed in (35., 37.5, 40.))


@lru_cache(maxsize=2048)
def _scalar_order_scores(peak):
    width = max(1.7, .0025*peak)
    answers = []
    for family in _NOMINAL_ORDERS:
        best = 0.
        for nominal in family:
            harmonic = round(peak/nominal)
            if harmonic >= 1:
                error = (peak-harmonic*nominal)/width
                best = max(best, math.exp(-.5*error*error-.04*harmonic))
        answers.append(best)
    return answers


@lru_cache(maxsize=4096)
def _scalar_order_weights(first, second):
    first_votes = _scalar_order_scores(first)
    second_votes = _scalar_order_scores(second)
    votes = tuple(math.exp(3.5*(a+b)) for a,b in zip(first_votes,second_votes))
    total = sum(votes)
    return votes[0]/total, votes[1]/total, votes[2]/total


def _life_interpolator(cuts, span):
    """Compile the equally spaced percentiles into an interpolation over measured energy."""
    from bisect import bisect_right
    points = tuple(map(float,cuts))
    values = tuple(float(span*p) for p in _CURVE_SURVIVAL)
    slopes = tuple((right-left)/(end-start) if end>start else 0.
                   for left,right,start,end in zip(values,values[1:],points,points[1:]))
    def at(value):
        if value < points[0]:
            return values[0]
        if value >= points[-1]:
            return values[-1]
        idx = bisect_right(points,value)-1
        return values[idx]+(value-points[idx])*slopes[idx]
    return at



def prepare_inference(model, head):
    ordinary = _compile_prediction(model, head)
    if ordinary is None:
        return None
    params = head.get("cohort_calibration")
    if params is not None:
        current = _compile_cohort(head, params, ordinary)
    else:
        current = ordinary
    if "energy_columns" not in head:
        return current

    original = _compile_prediction(model, _source_parameters(head))
    a,b,c,d = map(int, head["energy_columns"])
    la,lb,lc,ld = map(float, head["energy_bounds"][0])
    ua,ub,uc,ud = map(float, head["energy_bounds"][1])

    def predict_supported(row):
        outside = ((not la <= row[a] <= ua) + (not lb <= row[b] <= ub)
                   + (not lc <= row[c] <= uc) + (not ld <= row[d] <= ud))
        return original(row) if outside >= 2 else current(row)
    return predict_supported


def _compile_cohort(head, params, ordinary):
    target, rescue, bound, strength = map(float, params)
    fa, fb = map(int, head["order_cols"])
    complete = bool(head["cohort_complete"])

    def calibrated(row):
        estimate = ordinary(row)
        first, second = float(row[fa]),float(row[fb])
        if complete:
            high = .5*(_scalar_order_scores(first)[2]+_scalar_order_scores(second)[2])
            low = 1.-high
        else:
            power = _scalar_order_weights(first,second)[2]
            low = max(0., 1.-3.*power)
            high = max(0.,power-1./3.)
        change = low*min(0.,target-estimate) + rescue*high
        return max(0.,estimate + strength*min(bound,max(-bound,change)))
    return calibrated



def _compile_prediction(model, head):
    """Compile one immutable artifact for scalar requests; mixing stays with the controller."""
    if not head or "coef" not in head:
        return None
    predict_base = getattr(model,"predict_one",None)
    if predict_base is None:
        def predict_base(row):
            return float(model.predict(row[None])[0])
    projection, phase = feature_map(head)
    center, scale = head["center"], head["scale"]
    coef = head["coef"]
    cut = len(center)+1
    intercept = float(coef[0])
    linear,wave = coef[1:cut],coef[cut:]
    horizontal,vertical = map(int,head["rms_columns"])
    low_amp,high_amp = map(float,head["amplitude_bounds"])
    amp_span = max(high_amp-low_amp,1e-9)
    prior = float(head["prior"])
    scoped = "order_cols" in head
    if scoped:
        fa,fb = map(int,head["order_cols"])
        m0,m1,m2 = map(float,head["order_means"])
    support = "tail_cut" in head
    if support:
        cut_life,spread = float(head["tail_cut"]),float(head["tail_range"])
        centers,precision = head["tail_center"],head["tail_prec"]
        tl,tu = map(float,head["tail_threshold"])
        t_width = max(tu-tl,1e-9)
        coverage = float(head["tail_coverage"])
    has_curve = "curve_bands" in head
    if has_curve:
        band_a,band_b,band_c,band_d = map(int,head["curve_bands"])
        at0,at1,at2 = (_life_interpolator(cut,span)
                       for cut,span in zip(head["curve_cuts"],head["curve_spans"]))
        s0,s1,s2 = map(float,head["curve_short"])
        mature = bool(head["curve_mature"])
        if mature:
            impact_low,impact_high = map(float,head["curve_impact"])
            impact_span = max(impact_high-impact_low,1e-8)
            strong_cut = float(head["curve_base_cut"])
            strong_width = float(head["curve_base_width"])

    def predict_row(row):
        base = predict_base(row)
        z = (np.copysign(np.log1p(abs(row)),row)-center)/scale
        np.maximum(z,-6.,out=z)
        np.minimum(z,6.,out=z)
        residual = intercept + z@linear + np.cos(z@projection+phase)@wave
        estimate = max(0.,base+.85*residual)
        intensity = math.log(max(row[horizontal],row[vertical],1e-8))
        weight = .60*(1.-min(1.,max(0.,(intensity-low_amp)/amp_span)))
        current = (1.-weight)*estimate + weight*prior
        if scoped:
            slow,medium,fast = _scalar_order_weights(float(row[fa]),float(row[fb]))
            current += (.5/.60)*weight*(slow*m0+medium*m1+fast*m2-prior)
        if support and base>cut_life and current<base:
            diff = z-centers
            distance = (diff*diff*precision).sum(1).min()/len(z)
            familiar = 1.-min(1.,max(0.,(distance-tl)/t_width))
            current += coverage*min(1.,(base-cut_life)/spread)*familiar*(base-current)
        current = max(0.,current)
        if not has_curve:
            return float(current)
        if mature:
            impact = .5*(math.log(max(row[band_c],1e-12))+math.log(max(row[band_d],1e-12)))
            if impact-impact_low>=impact_span:
                return float(current)
            gate = 1.-min(1.,max(0.,(impact-impact_low)/impact_span))
        intensity = .5*(math.log(max(row[band_a],1e-12))+math.log(max(row[band_b],1e-12)))
        ranked = slow*at0(intensity)+medium*at1(intensity)+fast*at2(intensity)
        short = slow*s0+medium*s1+fast*s2
        change = ranked-current
        if not mature:
            return float(current + fast**2*change + .4*slow**2*min(0.,short-current))
        trusted = min(1.,max(0.,(base-strong_cut)/strong_width))
        drop = (1.-trusted)*(min(0.,change)+.5*(1.-fast)*min(0.,short-current))
        return float(current + .7*gate*(fast*max(change,0.)+drop))
    return predict_row
