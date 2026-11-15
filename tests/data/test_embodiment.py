"""Tests for `actionkit.data.embodiment`: named slots, layouts and embodiment specs (plan §4.3)."""

import json

import pytest
import torch

from actionkit.data.embodiment import EmbodimentSpec, Slot, SlotLayout, unified_layout

FRANKA = EmbodimentSpec(
    name="franka_libero",
    control_hz=20.0,
    action_slots=(Slot("eef_pos", 3, "delta"), Slot("eef_rot", 3, "axis_angle_delta"), Slot("gripper", 1, "open_low")),
    state_slots=(Slot("eef_pos", 3), Slot("eef_rot", 4, "quat_xyzw"), Slot("gripper_width", 2)),
    cameras=("front", "wrist"),
)
ALOHA = EmbodimentSpec(
    name="aloha",
    control_hz=50.0,
    action_slots=(Slot("left_joint_pos", 6), Slot("left_gripper", 1, "open_high")),
    state_slots=(Slot("left_joint_pos", 6),),
    cameras=("head",),
)


def test_layout_offsets_and_dim():
    layout = SlotLayout((Slot("a", 3), Slot("b", 1), Slot("c", 2)))
    assert layout.dim == 6
    assert layout.names == ("a", "b", "c")


def test_layout_rejects_duplicate_names():
    with pytest.raises(ValueError, match="duplicate"):
        SlotLayout((Slot("a", 3), Slot("a", 3)))


def test_pack_unpack_roundtrip_and_mask():
    layout = SlotLayout((Slot("a", 2), Slot("b", 1), Slot("c", 3)))
    values = {"a": torch.tensor([[1.0, 2.0], [3.0, 4.0]]), "c": torch.ones(2, 3)}  # leading time dim T=2
    vec, mask = layout.pack(values)
    assert vec.shape == (2, 6) and vec.dtype == torch.float32
    assert mask.tolist() == [True, True, False, True, True, True]
    assert torch.equal(vec[:, 2], torch.zeros(2))  # missing slot is zero-filled
    out = layout.unpack(vec)
    assert set(out) == {"a", "b", "c"}
    assert torch.equal(out["a"], values["a"]) and torch.equal(out["c"], values["c"])


def test_pack_rejects_unknown_slot_and_wrong_dim():
    layout = SlotLayout((Slot("a", 2),))
    with pytest.raises(KeyError, match="nope"):
        layout.pack({"nope": torch.zeros(2)})
    with pytest.raises(ValueError, match="'a'"):
        layout.pack({"a": torch.zeros(3)})


def test_pack_rejects_mismatched_leading_shapes():
    # Without this check a (1,) value would silently broadcast over a (2, 1) one.
    layout = SlotLayout((Slot("a", 1), Slot("b", 1)))
    with pytest.raises(ValueError, match="leading"):
        layout.pack({"a": torch.zeros(2, 1), "b": torch.zeros(1)})


def test_spec_layouts():
    assert FRANKA.action_layout.dim == 7
    assert FRANKA.state_layout.dim == 9


def test_spec_json_roundtrip():
    restored = EmbodimentSpec.from_dict(json.loads(json.dumps(FRANKA.to_dict())))
    assert restored == FRANKA
    assert isinstance(restored.action_slots[0], Slot)


def test_spec_from_dict_rejects_unknown_keys():
    d = FRANKA.to_dict()
    d["rotation_format"] = "quat_xyzw"
    with pytest.raises(ValueError, match="rotation_format"):
        EmbodimentSpec.from_dict(d)


def test_unified_layout_is_ordered_union():
    layout = unified_layout([FRANKA, ALOHA], "action")
    assert layout.names == ("eef_pos", "eef_rot", "gripper", "left_joint_pos", "left_gripper")
    assert unified_layout([FRANKA, ALOHA], "state").names == ("eef_pos", "eef_rot", "gripper_width", "left_joint_pos")


def test_unified_layout_shares_identical_slots():
    other = EmbodimentSpec(
        name="franka_real", control_hz=15.0, action_slots=FRANKA.action_slots, state_slots=(), cameras=()
    )
    assert unified_layout([FRANKA, other], "action").dim == 7


@pytest.mark.parametrize(
    "slot",
    [
        Slot("eef_rot", 3, "euler_xyz_delta"),  # same dim, different meaning
        Slot("eef_rot", 6, "rot6d_delta"),  # different dim
        Slot("gripper", 1, "open_high"),  # inverted gripper polarity
        Slot("eef_pos", 3, "absolute"),  # absolute vs delta
    ],
)
def test_unified_layout_rejects_conflicting_slots(slot):
    action_slots = tuple(slot if s.name == slot.name else s for s in FRANKA.action_slots)
    other = EmbodimentSpec(name="other", control_hz=10.0, action_slots=action_slots, state_slots=(), cameras=())
    with pytest.raises(ValueError, match=slot.name):
        unified_layout([FRANKA, other], "action")
