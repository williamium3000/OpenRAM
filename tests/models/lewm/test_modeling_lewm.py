"""LeWM on a tiny config (CPU): the common policy contract and the reference semantics the port relies on (the bit-exact
checks against the reference run on the server: scripts/parity/lewm*.py)."""

import dataclasses

import h5py
import numpy as np
import pytest
import torch
from torchvision import tv_tensors
from torchvision.transforms import v2

from openram.data.lewm import LeWMDataset, action_stats, train_split
from openram.eval.lewm import PlanningPolicy
from openram.models.lewm import LeWMConfig, LeWMPolicy, LeWMProcessor
from openram.models.lewm.convert_lewm_checkpoint import load_policy
from tests.models.lewm.tiny import make_samples, tiny_config
from tests.test_modeling_common import PolicyTesterMixin


class TestLeWMPolicy(PolicyTesterMixin):
    policy_class = LeWMPolicy
    processor_class = LeWMProcessor

    def get_config(self):
        return tiny_config()

    def get_processor(self, config):
        return LeWMProcessor(config)

    def get_samples(self, config, n):
        assert isinstance(config, LeWMConfig)
        return make_samples(config, n)

    def expected_action_shape(self, config, batch_size):
        assert isinstance(config, LeWMConfig)
        return (batch_size, config.horizon * config.frameskip, config.action_dim)

    def model_space_actions(self, model_inputs):
        """Normalized action blocks [B, T, frameskip * A] -> per-step [B, T * frameskip, A]."""
        a = model_inputs["action"]
        return a.reshape(a.size(0), -1, self.get_config().action_dim)

    def test_processor_train_infer_consistency(self):
        """Replaces the common P2 check: training windows hold T frames and no goal, inference the current frame and
        the goal; the current frame must be processed identically."""
        _, processor, samples = self._build()
        train, infer = processor(samples, mode="train"), processor(self._strip_targets(samples), mode="infer")
        assert torch.equal(infer["pixels"], train["pixels"][:, :1])
        assert infer["goal"].shape == infer["pixels"].shape

    def test_overfit_smoke(self):
        """Replaces the common check: LeWM's actions come from planning toward a goal image, not from regressing the
        training actions, so only the loss criterion applies (SIGReg keeps a floor, the prediction loss falls)."""
        policy, processor, samples = self._build()
        policy.train()
        inputs = processor(samples, mode="train")
        opt = torch.optim.Adam(policy.parameters(), lr=self.overfit_lr)
        torch.manual_seed(0)
        losses = []
        for _ in range(self.overfit_steps):
            out = policy(**inputs)
            opt.zero_grad(set_to_none=True)
            out.loss.backward()
            opt.step()
            losses.append(out.loss_dict["pred_loss"].item())
        w = self.overfit_window
        first, last = sum(losses[:w]) / w, sum(losses[-w:]) / w
        assert last < (1 - self.overfit_min_loss_drop) * first, f"pred_loss {first:.4f} -> {last:.4f}"


@pytest.fixture
def setup():
    torch.manual_seed(0)
    config = tiny_config()
    return LeWMPolicy(config).eval(), LeWMProcessor(config), config


def test_images_match_the_reference_eval_transform(setup):
    """le-wm eval.py: ToImage, ToDtype(float32, scale), Normalize(ImageNet), Resize(img_size) per CHW frame; the
    training transform (stable-pretraining's ToImage + Resize) runs the same torchvision kernels."""
    _, processor, config = setup
    ref = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
                      v2.Normalize(mean=list(config.image_mean), std=list(config.image_std)),
                      v2.Resize(size=config.encoder.image_size)])  # fmt: skip
    for size in (28, 40):  # identity resize, and a real one
        frames = torch.randint(0, 256, (3, size, size, 3), dtype=torch.uint8)
        expected = torch.stack([ref(tv_tensors.Image(np.transpose(f.numpy(), (2, 0, 1)))) for f in frames])
        assert torch.equal(processor.images(frames), expected)


def test_postprocess_is_standard_scaler_inverse_on_float32(setup):
    _, processor, config = setup
    a = torch.randn(3, 4, 2)
    x = a.numpy().copy()
    x *= np.array(config.plan_action_scale).astype(np.float32)  # sklearn 1.8: `xp.astype(self.scale_, X.dtype)`
    x += np.array(config.plan_action_mean).astype(np.float32)
    out = processor.postprocess_actions(a, [])
    assert out.dtype == torch.float32 and torch.equal(out, torch.from_numpy(x))


def test_training_actions_are_zscored_blocks_with_zeroed_padding(setup):
    _, processor, config = setup
    sample = make_samples(config, 1)[0]
    block = processor([sample], mode="train")["action"][0]
    a = (sample["action"] - torch.tensor([config.action_mean])) / torch.tensor([config.action_std])
    a[sample["action.is_pad"]] = 0.0
    assert block.shape == (config.num_frames, config.block_dim) and torch.equal(block.reshape(-1, 2), a)


def test_float64_actions_are_normalized_in_float64(setup):
    """Reacher's dataset stores float64 actions: the reference normalizes them in float64, then casts."""
    _, processor, config = setup
    sample = make_samples(config, 1)[0]
    sample["action"] = sample["action"].double() / 3
    a = ((sample["action"] - torch.tensor([config.action_mean], dtype=torch.float64))
         / torch.tensor([config.action_std], dtype=torch.float64)).float()  # fmt: skip
    a[sample["action.is_pad"]] = 0.0
    assert torch.equal(processor([sample], mode="train")["action"][0].reshape(-1, 2), a)


def test_loss_is_prediction_mse_plus_weighted_sigreg(setup):
    policy, processor, config = setup
    inputs = processor(make_samples(config, 2), mode="train")
    torch.manual_seed(1)
    out = policy(**inputs)
    emb = policy.encode(inputs["pixels"])
    pred = policy.predict(emb[:, :3], policy.action_encoder(inputs["action"])[:, :3])
    torch.manual_seed(1)
    sigreg = policy.sigreg(emb.transpose(0, 1))
    torch.testing.assert_close(out.loss_dict["pred_loss"], (pred - emb[:, 1:]).pow(2).mean())
    torch.testing.assert_close(out.loss, out.loss_dict["pred_loss"] + config.sigreg_weight * sigreg)


def test_sigreg_penalizes_collapse(setup):
    sigreg = setup[0].sigreg
    torch.manual_seed(0)
    gaussian = sigreg(torch.randn(3, 256, 16))
    collapsed = sigreg(torch.ones(3, 256, 16) + 0.01 * torch.randn(3, 256, 16))
    assert gaussian < 0.1 * collapsed


def test_rollout_starts_at_the_observation_and_is_causal_in_actions(setup):
    policy, _, config = setup
    for p in policy.predictor.parameters():  # AdaLN-zero init: actions would have no effect yet
        torch.nn.init.normal_(p, std=0.1)
    emb = torch.randn(1, 1, config.embed_dim)
    cand = torch.randn(1, 5, config.horizon, config.block_dim)
    with torch.no_grad():
        pred = policy.rollout(emb, cand)
        later = cand.clone()
        later[:, :, -1] += 1.0
        pred2 = policy.rollout(emb, later)
    assert pred.shape == (1, 5, config.horizon + 1, config.embed_dim)
    assert torch.equal(pred[:, :, 0], emb.expand(1, 5, -1))
    assert torch.equal(pred[:, :, :-1], pred2[:, :, :-1]) and not torch.equal(pred[:, :, -1], pred2[:, :, -1])


def test_cem_converges_to_the_cost_minimum(setup, monkeypatch):
    """CEM's update (mean / std of the top-k) on a known quadratic cost."""
    policy, _, config = setup
    target = torch.randn(1, config.horizon, config.block_dim)
    monkeypatch.setattr(policy, "cost", lambda emb, goal, cand: ((cand - target[:, None]) ** 2).sum((2, 3)))
    policy.config = dataclasses.replace(config, cem_steps=30, num_samples=200, topk=20)
    obs = {"emb": torch.zeros(2, 1, 16), "goal_emb": torch.zeros(2, 1, 16)}
    out = policy.sample_actions(obs, generator=torch.Generator().manual_seed(0))
    plan = out.actions.reshape(2, config.horizon, config.block_dim)
    torch.testing.assert_close(plan, target.expand(2, -1, -1), atol=1e-2, rtol=0)


def test_planning_encodes_each_env_alone(setup):
    """Batch-1 encodings (the reference solver's `batch_size=1`), stacked in env order."""
    policy, processor, config = setup
    samples = make_samples(config, 3)
    inputs = processor([{k: v for k, v in s.items() if not k.startswith(("action", "future"))} for s in samples],
                       mode="infer")  # fmt: skip
    with torch.no_grad():
        enc = policy.encode_observation(inputs)
        assert torch.equal(enc["emb"][1:2], policy.encode(inputs["pixels"][1:2]))
        assert torch.equal(enc["goal_emb"][2:3], policy.encode(inputs["goal"][2:3]))


def test_load_reference_state_dict(tmp_path, setup):
    policy, _, config = setup
    torch.save(policy.state_dict(), tmp_path / "weights.pt")
    loaded = load_policy(tmp_path, config)
    assert all(
        torch.equal(a, b) for a, b in zip(policy.state_dict().values(), loaded.state_dict().values(), strict=True)
    )


@pytest.fixture
def h5_file(tmp_path):
    lengths = [5, 30, 12]
    n = sum(lengths)
    g = np.random.default_rng(0)
    action = g.normal(size=(n, 2)).astype(np.float32)
    action[[4, 34, 46]] = np.nan  # the last step of each episode
    pixels = g.integers(0, 256, (n, 8, 8, 3), dtype=np.uint8)
    path = tmp_path / "toy.h5"
    with h5py.File(path, "w") as f:
        f["ep_len"] = np.array(lengths, dtype=np.int32)
        f["ep_offset"] = np.cumsum([0, *lengths[:-1]]).astype(np.int64)
        f["pixels"] = pixels
        f["action"] = action
        f["proprio"] = g.normal(size=(n, 4)).astype(np.float32)
    return path, lengths, pixels, action


def test_dataset_windows_are_the_reference_clips(h5_file):
    path, lengths, pixels, action = h5_file
    req = tiny_config().data_requirements()  # 4 frames every 2 steps, 8 actions
    ds = LeWMDataset(path, req)
    assert len(ds) == sum(n - 8 + 1 for n in lengths if n >= 8)
    s = ds[len(ds) - 1]  # episode 2, start 4: rows 35 + 4 ...
    g = 35 + 4
    assert torch.equal(s["observation.images.pixels"], torch.from_numpy(pixels[[g]]))
    assert torch.equal(s["future.images.pixels"], torch.from_numpy(pixels[[g + 2, g + 4, g + 6]]))
    assert s["action.is_pad"].tolist() == [False] * 7 + [True]
    assert torch.equal(s["action"][:7], torch.from_numpy(action[g : g + 7])) and (s["action"][7] == 0).all()


def test_action_stats(h5_file):
    path, _, _, a = h5_file
    a = a[~np.isnan(a).any(1)]
    stats = action_stats(path)
    assert stats["action_mean"] == tuple(torch.from_numpy(a).mean(0).tolist())
    assert stats["action_std"] == tuple(torch.from_numpy(a).std(0).tolist())
    np.testing.assert_allclose(stats["plan_action_mean"], a.astype(np.float64).mean(0), rtol=1e-14)
    np.testing.assert_allclose(stats["plan_action_scale"], a.astype(np.float64).std(0), rtol=1e-12)


@pytest.mark.parametrize("n", [11, 1003])
def test_train_split_is_random_split(n):
    data = torch.utils.data.TensorDataset(torch.arange(n))
    ref = torch.utils.data.random_split(data, [0.9, 1 - 0.9], generator=torch.Generator().manual_seed(3072))[0]
    assert train_split(n, 3072) == list(ref.indices)


def test_planning_policy_executes_the_whole_plan_then_replans(setup, monkeypatch):
    """stable-worldmodel's interface: one plan for all envs, popped one env action per step, replanned when empty."""
    policy, processor, config = setup
    plans = []
    predict = policy.predict_action

    def recorded_predict(inputs, **kw):
        out = predict(inputs, **kw)
        plans.append(out.actions)
        return out

    monkeypatch.setattr(policy, "predict_action", recorded_predict)
    s = config.encoder.image_size
    infos = {"pixels": np.zeros((2, 1, s, s, 3), np.uint8), "goal": np.full((2, 1, s, s, 3), 255, np.uint8)}
    planner = PlanningPolicy(policy, processor, torch.Generator().manual_seed(0))
    steps = config.horizon * config.frameskip
    actions = [planner.get_action(infos) for _ in range(steps + 1)]
    assert len(plans) == 2 and actions[0].shape == (2, config.action_dim) and actions[0].dtype == np.float32
    for t in range(steps):
        assert np.array_equal(actions[t], processor.postprocess_actions(plans[0][:, t : t + 1], [])[:, 0].numpy())
