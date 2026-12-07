from pathlib import Path
import numpy as np
from openmm_runner import OpenMMRepairService


class BinaryService(OpenMMRepairService):
    def __init__(self, physics_python, server_py, bundle, out_dir, **kwargs):
        self.folder = Path(out_dir).resolve()
        super().__init__(physics_python, server_py, bundle, out_dir, **kwargs)

    def request(self, payload):
        values = np.asarray(payload["xyz_A"], dtype=float)
        margins = self.composite_soft_max_move_A
        assert len(margins) == len(values) and all(0 <= m <= 0.4001 for m in margins)
        payload = dict(payload, composite_soft_max_move_A=margins)
        path = self.folder / "transport_input.npy"
        np.save(path, values, allow_pickle=False)
        reply = super().request({k: v for k, v in payload.items() if k != "xyz_A"} | dict(input_npy=str(path)))
        reply["coordinates_A"] = np.load(reply.pop("output_npy"), allow_pickle=False)
        return reply
