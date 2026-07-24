# Copyright 2026 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Tests for MJX-Warp FFI helpers."""

import tempfile

from absl.testing import absltest
import jax
from jax import numpy as jp
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P
import mujoco.mjx.warp as mjxw
from mujoco.mjx.warp import warp as wp
import numpy as np

try:
  from mujoco.mjx.third_party.warp._src.jax import ffi as warp_ffi
  from mujoco.mjx.warp import ffi
except ImportError:
  ffi = None
  warp_ffi = None


class FfiTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    if mjxw.WARP_INSTALLED:
      cls.tempdir = tempfile.TemporaryDirectory()
      wp.config.kernel_cache_dir = cls.tempdir.name

  @classmethod
  def tearDownClass(cls):
    super().tearDownClass()
    if hasattr(cls, 'tempdir'):
      cls.tempdir.cleanup()

  def test_shard_map_vma_propagates_through_scan(self):
    if not mjxw.WARP_INSTALLED:
      self.skipTest('Warp not installed.')
    if not hasattr(jax, 'shard_map') or not hasattr(jax.lax, 'pcast'):
      self.skipTest('JAX version does not support VMA checking.')
    if len(jax.devices()) < 2:
      self.skipTest('Test requires at least two JAX devices.')

    def copy(
        x: wp.array(dtype=wp.float32, ndim=1),
        out: wp.array(dtype=wp.float32, ndim=1),
    ):
      wp.copy(out, x)

    copy_ffi = ffi.jax_callable_variadic_tuple(
        copy, graph_mode=warp_ffi.JaxCallableGraphMode.NONE
    )
    mesh = Mesh(np.array(jax.devices()[:2]), ('replicas',))

    @jax.shard_map(
        mesh=mesh,
        in_specs=P('replicas'),
        out_specs=P('replicas'),
        check_vma=True,
    )
    def scan_copy(x):
      def body(carry, _):
        return copy_ffi(carry)[0], None

      return jax.lax.scan(body, x, None, length=2)[0]

    x = jp.arange(4, dtype=jp.float32)
    np.testing.assert_array_equal(scan_copy(x), x)


if __name__ == '__main__':
  absltest.main()
