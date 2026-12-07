"""Segment-safe trajectory verifier ensuring gap-free contiguous kinetic segments."""
import numpy as np
from window_policy import scoring_segments


def load_trajectory(path):
    with np.load(path, allow_pickle=False) as data:
        required = (
            "positions",
            "time_ns",
            "quality_schema_version",
            "frame_status",
            "prediction_valid_mask",
            "segment_id",
            "context_degraded",
        )
        if any(k not in data for k in required):
            raise ValueError("Guided trajectory archive requires complete quality metadata")
        values = {k: data[k] for k in required}
    n = len(values["positions"])
    if str(values["quality_schema_version"]) != "1" or any(len(values[k]) != n for k in required if k != "quality_schema_version"):
        raise ValueError("Invalid quality schema or frame lengths")
    status = values["frame_status"]
    valid = values["prediction_valid_mask"]
    if valid.dtype != np.bool_ or not np.array_equal(valid, np.isin(status, ["ACCEPTED", "RECOVERED"])):
        raise ValueError("Frame labels disagree with validity mask")
    if n < 1 or status[0] != "INITIAL" or not np.isfinite(values["positions"]).all():
        raise ValueError("Invalid initial frame or nonfinite coordinates")
    if not np.all(np.diff(values["time_ns"]) > 0):
        raise ValueError("Clock must increase")
    for i in np.flatnonzero(status == "HELD"):
        if i == 0 or not np.array_equal(values["positions"][i], values["positions"][i - 1]):
            raise ValueError("Held frame differs from previous safe anchor")
    values["geometry_frame_indices"] = np.flatnonzero(valid)
    values["dynamics_segments"] = scoring_segments(valid, values["segment_id"], values["context_degraded"])
    values["exploratory_post_gap_segments"] = scoring_segments(valid, values["segment_id"], values["context_degraded"], True)
    return values
