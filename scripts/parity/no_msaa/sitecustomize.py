"""Parity runs only (PYTHONPATH=scripts/parity/no_msaa): MuJoCo renders without MSAA.

LIBERO models use MuJoCo's default `offsamples=4`; NVIDIA's multisample resolve then differs by +-1 level between
identical draws (scripts/parity/libero_render.py), so no LIBERO eval, the reference's included, is bit-reproducible.
With `offsamples=0` rendering is deterministic, and the reference and ours can be compared bit for bit.
"""

try:
    import mujoco
except ImportError:  # not the simulator env
    pass
else:
    _from_xml_string = mujoco.MjModel.from_xml_string

    def _no_msaa(*args, **kwargs):
        model = _from_xml_string(*args, **kwargs)
        model.vis.quality.offsamples = 0
        return model

    mujoco.MjModel.from_xml_string = staticmethod(_no_msaa)
