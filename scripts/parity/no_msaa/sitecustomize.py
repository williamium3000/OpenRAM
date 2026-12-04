"""Parity runs only (PYTHONPATH=scripts/parity/no_msaa): MuJoCo renders without MSAA.

LIBERO models use MuJoCo's default `offsamples=4`; NVIDIA's multisample resolve then differs by +-1 level between
identical draws (scripts/parity/libero_render.py), so no LIBERO eval, the reference's included, is bit-reproducible.
With `offsamples=0` rendering is deterministic, and the reference and ours can be compared bit for bit. Models loaded
from XML strings (robosuite, ogbench) or paths (dm_control's suite, LeWM's Reacher).
"""

try:
    import mujoco
except ImportError:  # not the simulator env
    pass
else:

    def _no_msaa(load):
        def wrapped(*args, **kwargs):
            model = load(*args, **kwargs)
            model.vis.quality.offsamples = 0
            return model

        return staticmethod(wrapped)

    mujoco.MjModel.from_xml_string = _no_msaa(mujoco.MjModel.from_xml_string)
    mujoco.MjModel.from_xml_path = _no_msaa(mujoco.MjModel.from_xml_path)
