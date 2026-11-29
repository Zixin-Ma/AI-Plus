from hashlib import blake2b
"""Bounded, condition-aware neural residual on the continued C-MAPSS checkpoint."""
import numpy as np


ENGINE_USES_STATIC = True


def _regimes(x, centers):
    # These two sensor settings distinguish the six documented operating regimes.
    settings = x[:, [-3, -1]]
    return np.sum((settings[:, None] - centers) ** 2, axis=2).argmin(axis=1)


def _training_residual(raw, target, aligned=True):
    """Blend unconstrained and deployed residuals with bounded signed tail weights."""
    error = raw - target
    # The serving head clips the correction to 65 cycles and halves extensions.
    # A small outside-clip slope keeps a saturated training prediction movable.
    residual = error
    if aligned:
        scale = np.where(raw > 0., .50, 1.)
        clipped = np.clip(raw, -65/55, 65/55)
        slope = scale * np.where(abs(raw) < 65/55, 1., .08)
        residual = .40*error + .60*(scale*clipped-target)*slope
    weights = np.exp(np.clip(np.where(residual > 0., residual/.85, -residual/1.11), 0., 3.2))
    positive = residual > 0.
    for mask in (positive, ~positive):
        if np.any(mask):
            weights[mask] /= weights[mask].mean()
    return residual*(1+.15*(weights-1))


def _curvature_features(sensors, axes):
    projections = np.clip(sensors @ axes, -3., 3.)
    return .5*(projections**2-1.)


def _released_targets(y, index, previous):
    """Infer complete cycle runs only from labels already released for training."""
    default_levels = (.20, .45, .70)
    inherited = bool(previous.get("trajectory_support", False)) if previous else False
    if len(y) < 512:
        return y, default_levels, False, inherited
    steps = np.diff(y)
    cycles = np.isclose(steps, -1., atol=1e-6)
    if cycles.mean() < .93:
        # N-CMAPSS supplies many sensor readings at one cycle label.
        plateaus = np.mean(np.isclose(steps, 0., atol=1e-6)) >= .50
        return y, (.15, .50, .85) if plateaus else default_levels, plateaus, inherited
    starts = np.r_[0, 1 + np.flatnonzero(~cycles)]
    ends = np.r_[starts[1:], len(y)]
    lengths = ends - starts
    valid = lengths >= 16
    if valid.sum() < 8 or lengths[valid].sum() < .90 * len(y):
        return y, default_levels, False, inherited
    # Endpoint coverage estimates how much of a released trajectory was observed.
    remaining = np.median((y[ends - 1] / np.maximum(1., y[starts]))[valid])
    supported = (.005 <= remaining < .16) if index == 1 else inherited
    if remaining < .005:
        return y, default_levels, True, supported
    weight = .25 * float(np.clip((.10 - remaining) / .05, 0., 1.)) if supported else 0.
    if weight == 0.:
        return y, default_levels, False, supported
    unit = np.repeat(np.arange(len(starts)), lengths)
    lifespan = y[starts] + 1.
    # Weakly pool early-life labels across runs and taper to zero at failure.
    shift = (np.median(lifespan[valid]) - lifespan[unit]) * np.clip(
        y / np.maximum(1., lifespan[unit] - 1.), 0., 1.)
    return y + weight * np.clip(shift, -90., 90.) * valid[unit], default_levels, False, supported


def _use_iterate_average(y, index, stable):
    """Average late optimizer iterates when this release includes near-failure examples."""
    if stable or len(y) < 512:
        return False
    cycles = np.isclose(np.diff(y), -1., atol=1e-6)
    if cycles.mean() < .93:
        return False
    starts = np.r_[0, 1 + np.flatnonzero(~cycles)]
    ends = np.r_[starts[1:], len(y)]
    valid = (ends - starts) >= 16
    if valid.sum() < 8:
        return False
    remaining = np.median((y[ends-1] / np.maximum(1., y[starts]))[valid])
    return .005 <= remaining < .16 or (index == 1 and remaining < .005)


def _trajectory_tail(y):
    """Median unobserved lifetime fraction when ordered training runs are reliable."""
    if len(y) < 512:
        return None
    steps = np.isclose(np.diff(y), -1., atol=1.e-6)
    if steps.mean() < .93:
        return None
    starts = np.r_[0, 1 + np.flatnonzero(~steps)]
    ends = np.r_[starts[1:], len(y)]
    lengths = ends - starts
    valid = lengths >= 16
    if valid.sum() < 8 or lengths[valid].sum() < .9 * len(y):
        return None
    return float(np.median((y[ends-1] / np.maximum(1., y[starts]))[valid]))


def complete_trajectories(y):
    """Distinguish complete run-to-failure cohorts from right-truncated releases."""
    remaining = _trajectory_tail(y)
    return remaining is not None and remaining < .005


def risk_gradient(raw,target,aligned,strength,median=0.):
    """Penalize saturated errors with an asymmetric, sign-normalized soft maximum."""
    full=raw-target
    correction=np.where(raw>0.,.5,1.)
    clipped=np.clip(raw,-65/55,65/55)
    served=correction*clipped-target
    jac=correction*np.where(abs(raw)<65/55,1.,.08)
    if aligned:gradient=.4*full+.6*served*jac
    else:gradient=.70*full+.30*served*jac
    # Ground the emphasis in deployed prediction error even when the head saturates.
    weights=np.exp(np.minimum(np.maximum(served*55/10.,-served*55/13.)/3.,3.2))
    for mask in (served>=0,served<0):
        if np.any(mask):weights[mask]/=weights[mask].mean()
    robust=gradient/np.sqrt(1.+(gradient/.75)**2)
    return (gradient+median*(robust-gradient))*(1.+strength*(weights-1.))


def fit_neural(model, x, y, limit=24576, epochs=20, width=48, ordinal_weight=.7, stable=False, levels=(.20, .45, .70), soft=False, average=False,
               curvature=True, risk_strength=0., median_weight=0., progress=None, balance=False):
    rng = np.random.default_rng(145)
    if len(x) > limit:
        ids = rng.choice(len(x), limit, replace=False)
        x, y = x[ids], y[ids]
        if progress is not None:
            progress = progress[ids]
    centers, counts = np.unique(np.round(x[:, [-3, -1]]), axis=0, return_counts=True)
    centers = centers[np.argsort(-counts)[:8]]
    groups = _regimes(x, centers)
    means = np.stack([x[groups == k, :-3].mean(0) for k in range(len(centers))])
    scales = np.stack([x[groups == k, :-3].std(0) for k in range(len(centers))])
    inv_scale = 1 / np.maximum(scales, 1e-4)
    sensors = np.clip((x[:, :-3] - means[groups]) * inv_scale[groups], -6, 6)
    # Low-variance sensor contrasts and the main common-mode directions encode
    # different degradation patterns. All axes are learned from released rows.
    sensor_count = sensors.shape[1]
    curve_axis = None
    if curvature:
        cov = sensors.T @ sensors / len(sensors)
        eigenvalues, axes = np.linalg.eigh(cov)
        active = np.flatnonzero(eigenvalues > .035)
        if len(active) >= 6:
            chosen = np.r_[active[:3], active[-3:]]
            curve_axis = axes[:, chosen] / np.sqrt(eigenvalues[chosen] + .10)
            sensors = np.column_stack((sensors, _curvature_features(sensors, curve_axis)))
    base = model.predict(x).reshape(-1)
    design = np.column_stack((sensors, (base - 100) / 60, np.eye(len(centers))[groups])).astype(np.float32)
    target = ((y - base) / 55).astype(np.float32)
    thresholds = np.quantile(y, levels)
    if soft:
        bandwidth = max(2., .10 * float(np.quantile(y, .75) - np.quantile(y, .25)))
        logits = np.clip((thresholds - y[:, None]) / bandwidth, -30., 30.)
        near_threshold = (1 / (1 + np.exp(-logits))).astype(np.float32)
    else:
        near_threshold = (y[:, None] < thresholds).astype(np.float32)
    if balance:
        quartile = np.searchsorted(np.quantile(y, (.25,.50,.75)), y)
        environment = groups * 4 + quartile
        frequency = np.bincount(environment)
        normalizer = np.mean(frequency[frequency > 0])
        relative = (normalizer / frequency[environment])**.4
        importance = np.clip(relative, .70, 1.55).astype(np.float32)
        importance /= importance.mean()

    # The initial predictor and RNG state match the original head. Curvature
    # channels start at zero and are activated by gradients from released rows.
    weights = rng.normal(0, .22, (sensor_count + 1 + len(centers), width)).astype(np.float32)
    if curve_axis is not None:
        zeros = np.zeros((curve_axis.shape[1], width), dtype=np.float32)
        weights = np.vstack((weights[:sensor_count], zeros, weights[sensor_count:]))
    bias = np.zeros(width, dtype=np.float32)
    # Column zero predicts the standardised residual; other columns supervise
    # rank at three training-only lifetime thresholds for the optional stable-pool ordinal readout.
    channels = 4 if progress is None else 5
    output = np.zeros((width, channels), dtype=np.float32)
    output[:, 0] = rng.normal(0, .03, width)
    intercept = np.zeros(channels, dtype=np.float32)
    params = [weights, bias, output, intercept]
    first = [np.zeros_like(a) for a in params]
    second = [np.zeros_like(a) for a in params]
    averaged = [np.zeros_like(param) for param in params] if average else []
    snapshots = 0
    gradient = (_training_residual if risk_strength == 0. else
                lambda raw, target, aligned: risk_gradient(raw, target, aligned, risk_strength, median_weight))
    step = 0
    for epoch in range(epochs):
        order = rng.permutation(len(y))
        rate = .003 / (1 + epoch / 10)
        for idx in np.array_split(order, max(1, len(y) // 256)):
            batch = design[idx]
            hidden = np.tanh(batch @ weights + bias)
            delta = hidden @ output + intercept
            delta[:, 0] = gradient(delta[:, 0], target[idx], not stable) * (2 / len(idx))
            logits = np.clip(delta[:, 1:4], -30., 30.)
            delta[:, 1:4] = (1 / (1 + np.exp(-logits)) - near_threshold[idx]) * (ordinal_weight / (3*len(idx)))
            if progress is not None:
                wear = 1 / (1 + np.exp(-np.clip(delta[:, 4], -30., 30.)))
                delta[:, 4] = (wear - progress[idx]) * (.40 / len(idx))
            if balance:
                delta[:, 0] *= importance[idx]
            back = (delta @ output.T) * (1 - hidden*hidden)
            gradients = (batch.T @ back, back.sum(0), hidden.T @ delta, delta.sum(0))
            step += 1
            for param, momentum, variance, grad in zip(params, first, second, gradients):
                momentum *= .9
                momentum += .1 * grad
                variance *= .999
                variance += .001 * grad**2
                param -= rate * momentum / (1 - .9**step) / (np.sqrt(variance / (1 - .999**step)) + 1e-8)
        if average and epoch >= epochs * .50:
            for snapshot, param in zip(averaged, params):
                snapshot += param
            snapshots += 1
    if snapshots:
        for param, snapshot in zip(params, averaged):
            param[:] = snapshot / snapshots
    # Keep deployment arithmetic in the same precision as existing checkpoints.
    weights = weights.astype(float)
    bias = bias.astype(float)
    head = dict(centers=centers, means=means, inv_scale=inv_scale,
                w_sensor=weights[:-len(centers)-1].copy(), w_base=weights[-len(centers)-1] / 60,
                bias=bias + weights[-len(centers):] - weights[-len(centers)-1] * (100 / 60),
                output=55 * output[:, 0].astype(float), intercept=55 * intercept[:1].astype(float))
    if curve_axis is not None:
        head["curve_axis"] = curve_axis
        head["curve_weight"] = head["w_sensor"][sensor_count:].copy()
        head["w_sensor"] = head["w_sensor"][:sensor_count].copy()
    if stable:
        head.update(ord_out=output[:,1:4].astype(float), ord_bias=intercept[1:4].astype(float))
    return head


def _training_options(y, training):
    if training is None or _trajectory_tail(y) is None:
        return {}
    if training == "environment":
        return dict(balance=True)
    steps = np.isclose(np.diff(y), -1., atol=1.e-6)
    starts = np.r_[0, 1 + np.flatnonzero(~steps)]
    lengths = np.diff(np.r_[starts, len(y)])
    lifetime = np.repeat(y[starts], lengths)
    progress = np.clip(1. - y / np.maximum(1., lifetime), 0., 1.).astype(np.float32)
    return dict(progress=progress)


def _fit_established(model, x, y, index, previous=None, stable_release=False, training=None):
    """Train only when a new cohort, a newly complete cohort, or a mature repeat warrants it."""
    inherited = bool(previous and "w_sensor" in previous)
    stable = bool(stable_release and inherited)
    complete = complete_trajectories(y)
    options = _training_options(y, training)
    if stable and not complete:
        state = _calibrate_output(model, dict(previous), x, y, stable=True)
        return _median_calibration(model, state, x, y)

    partial = inherited and index > 1 and not complete
    if partial:
        # Unobserved lifetime endpoints make cohort-based target shrinkage unreliable.
        state = fit_neural(model, x, y, epochs=8, width=64, curvature=False,
                           risk_strength=.28, median_weight=.65, **options)
    else:
        target, levels, soft, supported = _released_targets(y, index, previous)
        if stable:
            state = fit_neural(model, x, target, epochs=20, width=48, ordinal_weight=.2,
                               stable=True, levels=levels, soft=soft, risk_strength=.5,
                               median_weight=.35, **options)
        else:
            state = fit_neural(model, x, target, epochs=12, width=64, levels=levels, soft=soft,
                               average=_use_iterate_average(y, index, stable), **options)
        state["trajectory_support"] = np.asarray(supported, dtype=np.int64)
    idx = np.linspace(0,len(x)-1,min(len(x),2048),dtype=int)
    estimate = predict_neural(model,state,x[idx],65.)
    lo,hi = np.quantile(estimate,[.35,.65])
    # Least squares shrinks extremes toward the mean. Correct the tails mildly
    # when released training lifetimes vary more than the model predictions.
    amp = np.clip(np.std(y)/max(1.,np.std(estimate)) - 1., .15,.7)
    state.update(health_lo=np.array(lo),health_hi=np.array(hi),health_amp=np.array(amp))
    state["extension_fraction"] = np.asarray(.50)
    if stable:
        state = _calibrate_ordinal(model, state, x, y)
        if "ord_coef" not in state:
            state.pop("ord_out")
            state.pop("ord_bias")
    if not partial and not stable:
        state = _calibrate_output(model, state, x, y, stable=False)
    return _median_calibration(model, state, x, y)


def _fit_plain(model, x, y, stable_release, training=None):
    """Fit the original residual geometry when complete degradation traces were withheld."""
    options = _training_options(y, training)
    if stable_release:
        head = fit_neural(model, x, y, epochs=20, width=48, ordinal_weight=.2,
                          stable=True, curvature=False, **options)
    else:
        head = fit_neural(model, x, y, epochs=12, width=64, curvature=False, **options)
    sample = np.linspace(0, len(x)-1, min(len(x), 2048), dtype=int)
    prediction = predict_neural(model, head, x[sample], 65.)
    low, high = np.quantile(prediction, [.35,.65])
    amplitude = np.clip(np.std(y) / max(1., np.std(prediction)) - 1., .15,.7)
    head.update(health_lo=np.asarray(low), health_hi=np.asarray(high), health_amp=np.asarray(amplitude),
                extension_fraction=np.asarray(.50))
    if stable_release:
        head = _calibrate_ordinal(model, head, x, y)
        if "ord_coef" not in head:
            head.pop("ord_out")
            head.pop("ord_bias")
    return head


def _release_key(x, y, count):
    digest = blake2b(digest_size=12)
    digest.update(memoryview(np.ascontiguousarray(x[:count], dtype="<f8")).cast("B"))
    digest.update(memoryview(np.ascontiguousarray(y[:count], dtype="<f8")).cast("B"))
    return np.frombuffer(digest.digest(), dtype=np.uint8).copy()


def _calibrate_append(model, head, x, y, count):
    """Try a bounded output update on a small verified append of newly released rows."""
    rng = np.random.default_rng(8804)
    old = rng.choice(count, min(count, 4096), replace=False)
    added = np.sort(rng.choice(np.arange(count,len(y)), min(4096,len(y)-count), replace=False))
    ids = np.r_[old, added]
    is_added = np.arange(len(ids)) >= len(old)
    rows, target = x[ids], y[ids]
    estimate = predict(model, head, rows)
    _, hidden = _ordinal_hidden(model, head, rows)
    baseline = model.predict(rows).reshape(-1)
    correction = hidden @ head["output"] + head["intercept"][0]
    slope = ((abs(correction) < 65.) & (baseline + correction > 0.)) * np.where(
        correction > 0., float(head.get("extension_fraction",1.)), 1.)
    jacobian = np.column_stack((hidden,np.ones(len(hidden)))) * slope[:,None]

    segments = np.r_[0,np.cumsum(~np.isclose(np.diff(y[count:]), -1.))]
    devices = segments[added-count]
    if len(np.unique(devices)) < 3:
        return dict(head)
    test = np.empty(len(ids), dtype=bool)
    test[:len(old)] = np.arange(len(old)) % 3 == 0
    test[len(old):] = devices % 3 == 0
    archive, incoming = test & ~is_added, test & is_added
    fit = ~test
    if not incoming.any() or not (fit & is_added).any():
        return dict(head)

    error = estimate - target
    rate = .4
    weights = np.where(is_added, rate/max(1,(is_added & fit).sum()),
                       (1-rate)/max(1,(~is_added & fit).sum())) * fit
    weights = weights / np.sqrt(1. + (error/90.)**2)
    gram = jacobian.T @ (jacobian*weights[:,None]) + np.eye(jacobian.shape[1])*.18
    step = np.linalg.solve(gram, -jacobian.T @ (weights*error))
    step /= max(1., np.sqrt(np.mean((jacobian@step)**2))/3.)

    for scale in (1., .5, .25):
        candidate = dict(head, output=head["output"] + scale*step[:-1],
                         intercept=head["intercept"] + scale*step[-1:])
        trial = predict(model,candidate,rows) - target
        if np.mean(trial[incoming]**2) >= np.mean(error[incoming]**2):
            continue
        if np.mean(trial[archive]**2) > 1.002*np.mean(error[archive]**2):
            continue
        if all(np.expm1(np.maximum(sign*trial[archive]/divisor,0.)).sum() <=
               1.04*np.expm1(np.maximum(sign*error[archive]/divisor,0.)).sum()
               for sign,divisor in ((1.,10.),(-1.,13.))):
            return candidate
    return dict(head)


def fit(model, x, y, index, previous=None, stable_release=False, training=None):
    """Keep the established learner and cheaply test a small verified feedback append."""
    count = int(previous.get("initial_count",0)) if previous else 0
    known = (0 < count <= len(y) and "initial_key" in previous and
             np.array_equal(previous["initial_key"],_release_key(x,y,count)))
    if known and count < len(y) <= 1.12 * count and "w_sensor" in previous:
        candidate = _calibrate_append(model, previous, x, y, count)
    else:
        candidate = _fit_established(model, x, y, index, previous, stable_release, training)

    if known:
        candidate["initial_count"] = np.asarray(count)
        candidate["initial_key"] = previous["initial_key"]
    elif complete_trajectories(y):
        candidate["initial_count"] = np.asarray(len(y))
        candidate["initial_key"] = _release_key(x,y,len(y))
    return candidate



def _group_calibration(model, head, x, y, objective="balanced"):
    """Fit a bounded regime-specific tail correction and check it on other engines."""
    if len(y) < 24576 + 512 or _trajectory_tail(y) is None or "group_knots" in head:
        return None
    indices = calibration_rows(y)[:12288]
    if len(indices) < 2048:
        return None

    devices = np.r_[0, np.cumsum(~np.isclose(np.diff(y), -1.))][indices]
    partition = (devices * 2654435761) % 5
    train = partition < 3
    if min(train.sum(), (~train).sum()) < 768:
        return None

    raw = x[indices]
    regime = _regimes(raw, head["centers"])
    prediction = predict(model, head, raw)
    error = prediction-y[indices]
    knots = np.unique(np.quantile(prediction[train], (.08, .28, .50, .72, .92)))
    if len(knots) != 5:
        return None
    interpolation = np.column_stack([np.interp(prediction, knots, row) for row in np.eye(len(knots))])
    regimes = len(head["centers"])
    indicators = np.eye(regimes)[regime]
    interactions = (indicators[:, :, None] * interpolation[:, None, :]).reshape(len(indices), -1)
    basis = np.column_stack((interpolation, interactions))

    group_count = np.bincount(devices[train], minlength=devices.max()+1)
    weights = 1. / np.sqrt(group_count[devices[train]])
    selected = error[train]
    if objective == "risk":
        # Temper the exact exponent to keep one mis-specified trajectory from setting the offsets.
        severity = np.exp(np.clip(np.maximum(selected/10., -selected/13.)/2.5, 0., 4.))
        for side in (selected > 0., selected <= 0.):
            if side.any():
                severity[side] /= np.average(severity[side], weights=weights[side])
        weights *= .35 + .65 * severity
    elif objective == "balanced":
        severity = np.exp(np.clip(np.maximum(selected/10., -selected/13.)/3.5, 0., 3.))
        for side in (selected > 0., selected <= 0.):
            if side.any():
                severity[side] /= np.average(severity[side], weights=weights[side])
        weights *= .68 + .32 * severity
    weights /= weights.sum()
    design = basis[train]
    penalty = np.r_[np.full(len(knots), .018), np.full(regimes * len(knots), .030)]
    gram = design.T @ (design*weights[:, None]) + np.diag(penalty)
    direction = np.linalg.solve(gram, -(weights*selected) @ design)
    if objective == "balanced":
        # Decrease both cost tails and the ordinary error in a common trust region.
        normals = [(weights*selected) @ design]
        for sign, divisor in ((1., 10.), (-1., 13.)):
            extent = sign*selected/divisor
            magnitudes = np.where(extent > 0., np.exp(np.minimum(extent, np.quantile(extent, .996))), 0.)
            stressed = (sign*magnitudes*weights) @ design / max(1., (magnitudes*weights).sum())
            normals.append(stressed)
        duals = np.linalg.solve(gram, np.asarray(normals).T).T
        for _ in range(12):
            for normal, dual in zip(normals, duals):
                direction -= max(0., normal @ direction)*dual/max(1.e-12, normal @ dual)

    already = direction[:len(knots)]
    offsets = already + direction[len(knots):].reshape(regimes, len(knots))
    offsets /= max(1., np.max(abs(offsets))/6.)
    impact = np.einsum("ij,ij->i", interpolation, offsets[regime])
    check = ~train
    old = error[check]
    validation_domains = regime[check]
    counts = np.bincount(validation_domains, minlength=regimes)
    variance = np.bincount(validation_domains, weights=old**2, minlength=regimes)
    severity = np.expm1(np.maximum(np.c_[old/10., -old/13.], 0.))
    max_tail = severity.sum(axis=0)
    for fraction in (1., .5, .25):
        updated = np.maximum(0., prediction[check]+fraction*impact[check])-y[indices[check]]
        new_loss = (updated**2).mean()
        if new_loss > 1.001 * (old**2).mean():
            continue
        by_domain = np.bincount(validation_domains, weights=updated**2, minlength=regimes)
        if np.any((counts > 80) & (by_domain > 1.015 * variance)):
            continue
        tail = np.expm1(np.maximum(np.c_[updated/10., -updated/13.], 0.))
        if np.any(tail.sum(axis=0) > 1.02*max_tail) or tail.sum() >= .98*max_tail.sum():
            continue
        # Both held-out engine sets must retain their ordinary error and total tail cost.
        for split in (partition[check] == 3, partition[check] == 4):
            if (split.sum() < 256 or (updated[split]**2).sum() > 1.004*(old[split]**2).sum()
                    or tail[split].sum() > 1.03*severity[split].sum()):
                break
        else:
            return dict(head, group_knots=knots, group_offsets=offsets*fraction)
    return None


def fit_candidates(model, x, y, index, previous=None, stable_release=False, anchor=None, training=None):
    """Offer two conservative blends when released trajectories are right-truncated."""
    tail = _trajectory_tail(y)
    inherited = bool(previous and "early_origin" in previous)
    if anchor is None or tail is None or (tail < .12 and not inherited):
        return {"engine": fit(model,x,y,index,previous,stable_release,training)}

    plain = _fit_plain(model,x,y,bool(stable_release and previous),training)
    parameters = {"anchor_"+k: anchor.params[k] for k in ("w1","b1","w2","b2")}
    plain.update(parameters, early_origin=np.asarray(True))
    return {"engine_0":dict(plain,anchor_mix=np.asarray(.25)),
            "engine_1":dict(plain,anchor_mix=np.asarray(.65))}


def _residual(head, z, base, group):
    value = z @ head["w_sensor"]
    if "curve_axis" in head:
        value = value + _curvature_features(z, head["curve_axis"]) @ head["curve_weight"]
    hidden = np.tanh(value + base * head["w_base"] + head["bias"][group])
    return hidden @ head["output"] + head["intercept"][0]


def predict_neural(model, head, x, correction_limit=None, base=None):
    if base is None:
        base = model.predict(x).reshape(-1)
    if len(x) == 1:
        centers = head["centers"]
        group = np.argmin((x[0, -3] - centers[:, 0]) ** 2 + (x[0, -1] - centers[:, 1]) ** 2)
        z = np.clip((x[0, :-3] - head["means"][group]) * head["inv_scale"][group], -6, 6)
        correction = _residual(head, z, base[0], group)
        if correction_limit is not None:
            correction = min(correction_limit, max(-correction_limit, correction))
        return np.maximum(0, base + correction)
    group = _regimes(x, head["centers"])
    z = np.clip((x[:, :-3] - head["means"][group]) * head["inv_scale"][group], -6, 6)
    correction = _residual(head, z, base[:, None], group)
    if correction_limit is not None:
        correction = np.clip(correction, -correction_limit, correction_limit)
    return np.maximum(0, base + correction)


def _predict_prior(model, head, x):
    base = model.predict(x).reshape(-1)
    p = predict_neural(model, head, x, correction_limit=65., base=base)
    if "health_amp" not in head:
        return p
    # Life extensions may delay maintenance. Preserve the full downward correction
    # and apply a fixed fraction to extensions beyond the continued backbone.
    fraction = float(head.get("extension_fraction", 1.))
    if len(x) == 1:
        value = float(p[0])
        high = float(head["health_hi"])
        low = float(head["health_lo"])
        tail = max(0., value-high) + min(0., value-low)
        correction = min(25., max(-25., .2*float(head["health_amp"])*tail))
        value = max(0., value+correction)
        p[0] = value - (1.-fraction)*max(0., value-base[0])
        return np.maximum(0., p)
    tails = np.maximum(0., p-head["health_hi"]) + np.minimum(0., p-head["health_lo"])
    p = np.maximum(0., p+np.clip(.2*head["health_amp"]*tails, -25., 25.))
    return np.maximum(0., p-(1.-fraction)*np.maximum(0., p-base))


def _ordinal_hidden(model, head, x):
    base = model.predict(x).reshape(-1)
    group = _regimes(x, head["centers"])
    z = np.clip((x[:,:-3]-head["means"][group])*head["inv_scale"][group], -6., 6.)
    value = z@head["w_sensor"]
    if "curve_axis" in head:
        value = value + _curvature_features(z, head["curve_axis"])@head["curve_weight"]
    hidden = np.tanh(value+base[:,None]*head["w_base"]+head["bias"][group])
    return group, hidden


def _ordinal_basis(head, prior, group, hidden):
    q = 1/(1+np.exp(-np.clip(hidden@head["ord_out"]+head["ord_bias"], -30., 30.)))
    age_proxy = np.clip((prior-100)/60, -2., 3.)
    return np.column_stack((np.ones(len(prior)), age_proxy, q, q*q, q*age_proxy[:,None],
                            np.eye(len(head["centers"]))[group]))


def _predict_core(model, head, x):
    prior = _predict_prior(model, head, x)
    if "ord_coef" in head:
        group, hidden = _ordinal_hidden(model, head, x)
        delta = _ordinal_basis(head, prior, group, hidden)@head["ord_coef"]
        prior = np.maximum(0., prior+np.clip(delta, -10., 10.))
    return prior


def predict(model, head, x):
    prior = _predict_core(model, head, x)
    if "risk_knots" in head:
        prior = np.maximum(0., prior + np.interp(prior, head["risk_knots"], head["risk_offsets"]))
    if "anchor_mix" in head:
        z = np.clip((x-model.mean)/model.scale, -10.,10.)
        hidden = np.tanh(z@head["anchor_w1"] + head["anchor_b1"])
        raw = (hidden@head["anchor_w2"] + head["anchor_b2"]).reshape(-1)
        ref = np.maximum(0., raw*model.meta["target_scale"] + model.meta["target_mean"])
        prior = ref + float(head["anchor_mix"])*(prior-ref)
    if "group_knots" in head:
        groups = _regimes(x, head["centers"])
        for group in np.unique(groups):
            take = groups == group
            prior[take] = np.maximum(0., prior[take] + np.interp(
                prior[take], head["group_knots"], head["group_offsets"][group]))
    return prior


def calibration_rows(y):
    """Disjoint from the neural, ordinal and V8 readout samples."""
    if len(y)<24576+512:
        return np.array([],int)
    allowed=np.ones(len(y),bool)
    rng=np.random.default_rng(145)
    allowed[rng.choice(len(y),24576,replace=False)]=False
    allowed[_reserve_rows(len(y))]=False
    allowed[_reserve_rows(len(y),separate_ordinal=True)]=False
    ids=np.flatnonzero(allowed)
    if len(ids)<2048:return np.array([],int)
    return np.random.default_rng(949).choice(ids,min(32768,len(ids)),replace=False)


def _median_calibration(m,h,x,y):
    """Fit median offsets in supported lifetime bands; project against signed tail gradients."""
    ids=calibration_rows(y)
    if not len(ids):return h
    prior=_predict_core(m,h,x[ids])
    labels=y[ids];err=prior-labels
    knots=np.unique(np.quantile(prior,np.linspace(.04,.96,9)))
    if len(knots)<4:return h
    weights=np.column_stack([np.interp(prior,knots,row) for row in np.eye(len(knots))])
    units=np.r_[0,np.cumsum(~np.isclose(np.diff(y),-1.))][ids]
    f=(units*2654435761)%5
    tr=f!=0
    if min(tr.sum(),(~tr).sum())<512:return h
    z,e=weights[tr],err[tr]
    # One smoothed-L1 Newton step initialized at the incumbent median correction.
    huber=1./np.maximum(6.,abs(e))
    gram=z.T@(z*huber[:,None])/len(z)+np.eye(z.shape[1])*.0015
    delta=np.linalg.solve(gram,-z.T@(huber*e)/len(z))
    constraints=[z.T@e/len(z)]
    for sign,den in ((1.,10.),(-1.,13.)):
        ex=sign*e/den
        for temperature in (1.,2.):
            u=sign*np.exp(np.minimum(ex/temperature,np.quantile(ex/temperature,.999)))
            constraints.append(u@z/max(1e-10,abs(u).sum()))
    duals=[np.linalg.solve(gram,g) for g in constraints]
    for _ in range(12):
        for g,d in zip(constraints,duals):
            delta-=max(0.,g@delta)*d/max(1e-10,g@d)
    delta/=max(1.,np.max(abs(delta))/5.)
    for alpha in (1.,.6,.3):
        err2=err[~tr]+(weights[~tr]@delta)*alpha;old=err[~tr]
        if np.mean(abs(err2))>=np.mean(abs(old)) or np.mean(err2**2)>np.mean(old**2)*1.001:continue
        a=np.expm1(np.maximum(err2/10.,-err2/13.)).sum()
        b=np.expm1(np.maximum(old/10.,-old/13.)).sum()
        if a<=b*1.025:
            return dict(h,risk_knots=knots,risk_offsets=delta*alpha)
    return h


def _reserve_rows(n, separate_ordinal=False):
    if n < 24576 + 512:
        return np.empty(0, dtype=int)
    rng = np.random.default_rng(145)
    free = np.ones(n, dtype=bool)
    free[rng.choice(n, 24576, replace=False)] = False
    pool = np.flatnonzero(free)
    ordinal = rng.choice(pool, min(len(pool), 16384), replace=False)
    if not separate_ordinal:
        return ordinal
    free[ordinal] = False
    pool = np.flatnonzero(free)
    if len(pool) < 512:
        return np.empty(0, dtype=int)
    return np.random.default_rng(621).choice(pool, min(16384, len(pool)), replace=False)


def _calibrate_output(model, head, x, y, stable):
    """Fit a readout update on reserved rows, then check lifetime bands and both cost tails."""
    ids = _reserve_rows(len(y), separate_ordinal=stable)
    if not len(ids):
        return head
    xx, target = x[ids], y[ids]
    error = _predict_core(model, head, xx) - target
    base = model.predict(xx).reshape(-1)
    _, hidden = _ordinal_hidden(model, head, xx)
    raw = hidden @ head["output"] + head["intercept"][0]
    value = np.maximum(0., base + np.clip(raw, -65., 65.))
    tail = np.maximum(0., value-head["health_hi"]) + np.minimum(0., value-head["health_lo"])
    amp = .2 * float(head["health_amp"])
    pre = np.maximum(0., value + np.clip(amp*tail, -25., 25.))
    slope = ((np.abs(raw) < 65.) & (value > 0.)).astype(float)
    slope *= 1 + amp*((tail != 0.) & (np.abs(amp*tail) < 25.))
    slope *= np.where(pre > base, float(head["extension_fraction"]), 1.)
    jac = np.column_stack((hidden, np.ones(len(ids)))) * slope[:,None]
    bands = np.searchsorted(np.quantile(target, [.2, .4, .6, .8]), target)
    fit_rows = np.arange(len(ids)) % 2 == 0
    check = ~fit_rows

    def band_ratios(err, rows):
        groups = bands[rows]
        loss = np.bincount(groups, weights=err[rows]**2, minlength=5)
        reference = np.bincount(groups, weights=(base[rows]-target[rows])**2, minlength=5)
        return loss / (100. + reference)

    ratios = band_ratios(error, fit_rows)
    importance = np.exp(np.clip(2.5*(ratios - ratios.mean()), -1.5, 1.5))
    importance /= importance.mean()
    weights = (.5 + .5*importance[bands])[fit_rows]
    j, e = jac[fit_rows], error[fit_rows]
    curvature = j.T @ (j*weights[:,None])/len(j) + np.eye(j.shape[1])*.06
    delta = np.linalg.solve(curvature, -j.T @ (weights*e)/len(j))
    normals = []
    for sign, scale in ((1., 10.), (-1., 13.)):
        exponent = sign*e/scale
        for trim in (.975, .998):
            v = sign*np.where(exponent > 0., np.exp(np.minimum(exponent, np.quantile(exponent, trim))), 0.)
            normal = v @ j / max(1., np.abs(v).sum())
            dual = np.linalg.solve(curvature, normal)
            normals.append((normal, dual, max(1e-10, normal @ dual)))
    for _ in range(12):
        for normal, dual, denom in normals:
            delta -= max(0., normal @ delta)*dual/denom
    delta /= max(1., np.sqrt(np.mean((j @ delta)**2))/6.)

    def tails(err):
        return np.array([np.mean(np.expm1(np.clip(sign*err[check]/scale, 0., 16.)))
                         for sign, scale in ((1., 10.), (-1., 13.))])

    ceiling = tails(error)*1.025
    max_band = band_ratios(error, check).max() + .002
    max_error = np.mean(error[check]**2)*1.0005
    for step in (.8, .45, .2):
        updated = dict(head, output=head["output"] + step*delta[:-1],
                       intercept=head["intercept"] + step*delta[-1])
        trial = _predict_core(model, updated, xx) - target
        if (np.mean(trial[check]**2) <= max_error and band_ratios(trial, check).max() <= max_band
                and np.all(tails(trial) <= ceiling)):
            return updated
    return head


def _calibrate_ordinal(model, head, x, y):
    ids = _reserve_rows(len(y))
    if not len(ids):
        return head
    xx = x[ids]
    prior = _predict_core(model, head, xx)
    group, hidden = _ordinal_hidden(model, head, xx)
    design = _ordinal_basis(head, prior, group, hidden)
    error = prior-y[ids]
    covariance = design.T@design/len(ids) + np.eye(design.shape[1])*.015
    coef = np.linalg.solve(covariance, -design.T@error/len(ids))
    # Project the RMSE descent direction against both NASA tails. Upper clipping
    # at two quantiles prevents any single engine from determining the direction.
    directions = []
    for sign, scale in ((1., 10.), (-1., 13.)):
        exponent = sign*error/scale
        for quantile in (.97, .997):
            trimmed = np.minimum(exponent, np.quantile(exponent, quantile))
            weights = sign*np.where(exponent>0, np.exp(trimmed), 0.)
            normal = weights@design/max(1., np.abs(weights).sum())
            dual = np.linalg.solve(covariance, normal)
            directions.append((normal, dual, max(1e-9, normal@dual)))
    for _ in range(12):
        for normal, dual, denom in directions:
            coef -= max(0., float(normal@coef))/denom*dual
    for fraction in (.7, .4, .2):
        delta = np.clip(design@(coef*fraction), -10., 10.)
        if all(np.sum(np.expm1(np.clip(sign*(error+delta)/scale, 0., 22.))) <=
               np.sum(np.expm1(np.clip(sign*error/scale, 0., 22.)))*(1+1e-7)
               for sign, scale in ((1., 10.), (-1., 13.))):
            head["ord_coef"] = coef*fraction
            break
    return head


def prepare_inference(model, head):
    """Prepare an equivalent fixed head for streaming single-sample inference."""
    if "w_sensor" not in head:
        return None
    centers = head["centers"]
    center_a, center_b = centers[:, 0], centers[:, 1]
    means, inv_scale = head["means"], head["inv_scale"]
    w_sensor, w_base = head["w_sensor"], head["w_base"]
    bias, output, intercept = head["bias"], head["output"], float(head["intercept"][0])
    low = float(head.get("health_lo", 0.))
    high = float(head.get("health_hi", 0.))
    amplitude = .2*float(head.get("health_amp", 0.))
    fraction = float(head.get("extension_fraction", 1.))

    axes = head.get("curve_axis")
    curve_weight = head.get("curve_weight")
    ordinal = head.get("ord_coef")
    if ordinal is not None:
        ord_out, ord_bias = head["ord_out"], head["ord_bias"]

    # Work from one contiguous projection per input vector. The nonlinear
    # curvature channels still see exactly the normalized and clipped sensors.
    projected = np.ascontiguousarray(np.column_stack((w_sensor,axes))) if axes is not None else w_sensor
    width = w_sensor.shape[1]
    sensor_count = len(means[0])
    integer_centers = np.array_equal(centers, np.rint(centers))
    lookup = {(int(a),int(b)):i for i,(a,b) in enumerate(centers)} if integer_centers else {}
    combined = np.ascontiguousarray(np.column_stack((output,ord_out))) if ordinal is not None else None
    reciprocal = 1/model.scale
    bw,bb,bo,bi = (model.params[k] for k in ("w1","b1","w2","b2"))
    target_scale, target_mean = model.meta["target_scale"],model.meta["target_mean"]

    anchor_mix = head.get("anchor_mix")
    knots, offsets = head.get("risk_knots"), head.get("risk_offsets")
    group_knots, group_offsets = head.get("group_knots"), head.get("group_offsets")
    if anchor_mix is not None:
        alpha = float(anchor_mix)
        aw, ab, ao, ai = (head["anchor_"+k] for k in ("w1","b1","w2","b2"))
        ao = ao[:,0]
        ai = float(ai[0])

        def anchor_blend(value, z):
            if knots is not None:
                value = max(0., value + float(np.interp(value, knots, offsets)))
            anchor_raw = float(np.tanh(z@aw+ab)@ao+ai)
            reference = max(0., anchor_raw*target_scale + target_mean)
            return reference + alpha*(value-reference)

    def one(row):
        z=(row-model.mean)*reciprocal
        np.maximum(z,-10.,out=z)
        np.minimum(z,10.,out=z)
        bh=np.tanh(z@bw+bb)
        base=max(0.,float(bh@bo[:,0]+bi[0])*target_scale+target_mean)
        a,b=float(row[-3]),float(row[-1])
        ia,ib=round(a),round(b)
        group=lookup.get((ia,ib))
        # A matched integer lattice point is nearest within its open cell.
        # Boundary or unseen cells use the original exact tie-breaking order.
        if group is None or abs(a-ia)>=.5 or abs(b-ib)>=.5:
            group=np.argmin((a-center_a)**2+(b-center_b)**2)
        sensors=(row[:sensor_count]-means[group])*inv_scale[group]
        np.maximum(sensors,-6.,out=sensors)
        np.minimum(sensors,6.,out=sensors)
        proj=sensors@projected
        value=proj[:width]
        if axes is not None:
            curve=proj[width:]
            np.maximum(curve,-3.,out=curve)
            np.minimum(curve,3.,out=curve)
            value+=((curve*curve-1.)*.5)@curve_weight
        h=np.tanh(value+base*w_base+bias[group])
        if combined is None:
            residual=float(h@output+intercept)
        else:
            logits=h@combined
            residual=float(logits[0]+intercept)
        value=max(0.,base+min(65.,max(-65.,residual)))
        tail=max(0.,value-high)+min(0.,value-low)
        value=max(0.,value+min(25.,max(-25.,amplitude*tail)))
        prior=max(0.,value-(1.-fraction)*max(0.,value-base))
        if ordinal is not None:
            logits=logits[1:]+ord_bias
            np.minimum(logits,30.,out=logits)
            np.maximum(logits,-30.,out=logits)
            q=1/(1+np.exp(-logits))
            t=min(3.,max(-2.,(prior-100)/60))
            delta=ordinal[0]+t*ordinal[1]+q@(ordinal[2:5]+q*ordinal[5:8]+t*ordinal[8:11])+ordinal[11+group]
            prior = max(0.,prior+min(10.,max(-10.,delta)))
        if anchor_mix is not None:
            prior = anchor_blend(prior,z)
        elif knots is not None:
            prior = max(0., prior + float(np.interp(prior, knots, offsets)))
        if group_knots is not None:
            prior = max(0., prior + float(np.interp(prior, group_knots, group_offsets[group])))
        return prior

    return one
