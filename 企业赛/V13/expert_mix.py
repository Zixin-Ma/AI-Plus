"""One immutable deployed expert reference for bounded, non-nested lifetime mixtures."""
import copy
import json

import numpy as np

PREFIX = "mentor_"
PARAMETERS = ("w1","b1","w2","b2")


def without_reference(head):
    return {key:value for key,value in head.items() if not key.startswith(PREFIX)}


def reference(model, head):
    if "mentor_meta" in head:
        return {key:value.copy() for key,value in head.items()
                if key.startswith(PREFIX) and key != "mentor_share"}
    result = {
        "mentor_meta": np.asarray(json.dumps(model.meta,sort_keys=True)),
        "mentor_mean": model.mean.copy(),
        "mentor_scale": model.scale.copy(),
    }
    result.update({"mentor_model_"+key:model.params[key].copy() for key in PARAMETERS})
    result.update({"mentor_head_"+key:np.asarray(value).copy()
                   for key,value in without_reference(head).items()})
    return result


def attach(head, snapshot, share):
    if not 0. <= share <= 1.:
        raise ValueError("A mixture share must lie in [0,1]")
    return {**without_reference(head), **snapshot, "mentor_share":np.asarray(share)}


def restore(model, head):
    share=float(head["mentor_share"])
    if not np.isfinite(share) or not 0. <= share <= 1.:
        raise ValueError("Invalid deployed-expert mixture share")
    teacher=copy.copy(model)
    teacher.meta=json.loads(str(head["mentor_meta"].item()))
    teacher.mean=head["mentor_mean"]
    teacher.scale=head["mentor_scale"]
    teacher.params={key:head["mentor_model_"+key] for key in PARAMETERS}
    correction={key[len("mentor_head_"):]:value for key,value in head.items()
                if key.startswith("mentor_head_")}
    if "mentor_share" in correction:
        raise ValueError("Nested expert mixtures are unsupported")
    return teacher,correction
