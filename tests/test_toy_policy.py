"""Runs the common policy tests on the toy policy, which validates the mixin and the base classes."""

from tests.test_modeling_common import PolicyTesterMixin
from tests.toy_policy import ToyConfig, ToyPolicy, ToyProcessor, make_toy_samples, make_toy_stats


class TestToyPolicy(PolicyTesterMixin):
    policy_class = ToyPolicy
    processor_class = ToyProcessor
    overfit_steps = 2000  # flow matching on 4 samples converges slowly in action space; still ~2 s on CPU

    def get_config(self):
        return ToyConfig()

    def get_stats(self, config: ToyConfig):
        return make_toy_stats(config)

    def get_samples(self, config: ToyConfig, n):
        return make_toy_samples(config, n)

    def expected_action_shape(self, config: ToyConfig, batch_size):
        return (batch_size, config.horizon, config.action_dim)
