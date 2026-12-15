"""Headless unit tests for Quicksilver Python C ABI bindings."""

from __future__ import annotations

import ctypes
import gc
import unittest

import quicksilver as qs


class TestAbiLayouts(unittest.TestCase):
    """Verify ctypes struct sizes and enum ordinals match include/quicksilver_ext.h."""

    def test_struct_sizes_64bit(self) -> None:
        if ctypes.sizeof(ctypes.c_void_p) != 8:
            self.skipTest("64-bit ABI layout assertions require 64-bit pointers")
        self.assertEqual(ctypes.sizeof(qs.TensorView), 136)
        self.assertEqual(ctypes.sizeof(qs.OpContext), 96)
        self.assertEqual(ctypes.sizeof(qs.OpDesc), 56)

    def test_enum_values(self) -> None:
        self.assertEqual(int(qs.BackendKind.METAL), 0)
        self.assertEqual(int(qs.BackendKind.CUDA), 1)
        self.assertEqual(int(qs.BackendKind.HIP), 2)
        self.assertEqual(int(qs.BackendKind.RDNA4_HSA), 3)
        self.assertEqual(qs.QS_BACKEND_MASK_RDNA4, 1 << 3)

        self.assertEqual(int(qs.DType.BOOL), 0)
        self.assertEqual(int(qs.DType.FLOAT16), 9)
        self.assertEqual(int(qs.DType.FLOAT32), 10)
        self.assertEqual(int(qs.DType.BFLOAT16), 11)


class TestLibQuicksilverHeadless(unittest.TestCase):
    """Headless C ABI runtime verification against libquicksilver."""

    @classmethod
    def setUpClass(cls) -> None:
        qs.load_lib()

    def tearDown(self) -> None:
        qs.PluginRegistry.unload_plugins()

    def test_version_and_abi(self) -> None:
        self.assertEqual(qs.abi_version(), qs.QUICKSILVER_ABI_VERSION)
        self.assertEqual(qs.abi_version(), 1)
        self.assertEqual(qs.version(), "0.1.0")
        self.assertIsInstance(qs.last_error(), str)

    def test_backend_discovery_and_queries(self) -> None:
        discovered = qs.discover_backends()
        self.assertIsInstance(discovered, int)
        self.assertGreaterEqual(discovered, 0)
        for kind in qs.BackendKind:
            loaded = qs.is_backend_loaded(kind)
            self.assertIsInstance(loaded, bool)
            name = qs.backend_name(kind)
            self.assertTrue(name is None or isinstance(name, str))

    def test_replay_graph_lifecycle(self) -> None:
        with qs.ReplayGraph() as graph:
            self.assertEqual(graph.cmd_count, 0)
            self.assertGreater(graph.handle, 0)
        # Closed graph must reject further access and tolerate idempotent close()
        graph.close()
        with self.assertRaises(qs.QuicksilverError):
            _ = graph.cmd_count

    def test_plugin_registry_roundtrip(self) -> None:
        reg = qs.PluginRegistry()
        self.assertEqual(reg.plugin_count(), 0)
        self.assertEqual(reg.op_count(), 0)
        self.assertEqual(reg.list_ops(), [])
        self.assertFalse(reg.has_op("py.test.noop"))

        invoked = {"count": 0, "backend_kind": -1}

        @qs.OpInvokeFn
        def _invoke(ctx_ptr: ctypes.POINTER(qs.OpContext), _userdata: int) -> int:
            invoked["count"] += 1
            invoked["backend_kind"] = ctx_ptr.contents.backend_kind
            return 0

        desc = qs.OpDesc(
            abi_version=qs.QS_PLUGIN_ABI_VERSION,
            backends_mask=qs.QS_BACKEND_MASK_ALL,
            min_inputs=0,
            max_inputs=4,
            num_outputs=0,
            flags=qs.QS_OP_FLAG_DETERMINISTIC | qs.QS_OP_FLAG_REPLAYABLE,
            name=b"py.test.noop",
            userdata=None,
            invoke=_invoke,
        )
        reg.register_op(desc)
        self.assertEqual(reg.op_count(), 1)
        self.assertTrue(reg.has_op("py.test.noop"))
        self.assertEqual(reg.list_ops(), ["py.test.noop"])

        ctx = qs.OpContext(
            abi_version=qs.QS_PLUGIN_ABI_VERSION,
            backend_kind=int(qs.BackendKind.METAL),
        )
        reg.invoke_op("py.test.noop", ctx)
        self.assertEqual(invoked["count"], 1)
        self.assertEqual(invoked["backend_kind"], int(qs.BackendKind.METAL))

        reg.unregister_op("py.test.noop")
        self.assertEqual(reg.op_count(), 0)
        self.assertFalse(reg.has_op("py.test.noop"))
        self.assertEqual(reg.list_ops(), [])

    def test_plugin_registry_retains_op_desc_across_gc(self) -> None:
        calls = {"n": 0}

        def _register_ephemeral() -> None:
            @qs.OpInvokeFn
            def _ephemeral_invoke(_ctx_ptr: ctypes.POINTER(qs.OpContext), _userdata: int) -> int:
                calls["n"] += 1
                return 0

            desc = qs.OpDesc(
                abi_version=qs.QS_PLUGIN_ABI_VERSION,
                backends_mask=qs.QS_BACKEND_MASK_ALL,
                min_inputs=0,
                max_inputs=1,
                num_outputs=0,
                flags=qs.QS_OP_FLAG_DETERMINISTIC,
                name=b"py.test.gc_safe",
                userdata=None,
                invoke=_ephemeral_invoke,
            )
            qs.PluginRegistry.register_op(desc)

        _register_ephemeral()
        gc.collect()
        self.assertIn("py.test.gc_safe", qs.PluginRegistry._registered_ops)

        ctx = qs.OpContext(
            abi_version=qs.QS_PLUGIN_ABI_VERSION,
            backend_kind=int(qs.BackendKind.METAL),
        )
        qs.PluginRegistry.invoke_op("py.test.gc_safe", ctx)
        self.assertEqual(calls["n"], 1)

        qs.PluginRegistry.unregister_op("py.test.gc_safe")
        self.assertNotIn("py.test.gc_safe", qs.PluginRegistry._registered_ops)

        _register_ephemeral()
        self.assertIn("py.test.gc_safe", qs.PluginRegistry._registered_ops)
        qs.PluginRegistry.unload_plugins()
        self.assertEqual(qs.PluginRegistry._registered_ops, {})

    def test_error_handling(self) -> None:
        with self.assertRaises(qs.QuicksilverError):
            qs.init_backend(999)
        with self.assertRaises(qs.QuicksilverError):
            qs.load_backend("/nonexistent/quicksilver/libmissing_backend.dylib")
        with self.assertRaises(qs.QuicksilverError):
            qs.PluginRegistry.load_plugin("/nonexistent/quicksilver/libmissing_plugin.dylib")
        with self.assertRaises(qs.QuicksilverError):
            qs.PluginRegistry.load_plugin_entrypoint(
                "/nonexistent/quicksilver/libmissing_plugin.dylib",
                "qs_plugin_init_rdna4",
            )
        with self.assertRaises(qs.QuicksilverError):
            qs.PluginRegistry.load_plugin_entrypoint(
                "/nonexistent/quicksilver/libmissing_plugin.dylib",
                "qs_plugin_init_metal",
                "qs_plugin_shutdown_metal",
            )
        with self.assertRaises(qs.QuicksilverError):
            qs.PluginRegistry.load_plugin_for_backend(
                "/nonexistent/quicksilver/libmissing_plugin.dylib",
                qs.BackendKind.RDNA4_HSA,
            )
        with self.assertRaises(qs.QuicksilverError):
            qs.PluginRegistry.load_plugin_for_backend(
                "/nonexistent/quicksilver/libmissing_plugin.dylib",
                999,
            )
        with self.assertRaises(qs.QuicksilverError):
            qs.PluginRegistry.load_plugin_for_endpoint(
                "/nonexistent/quicksilver/libmissing_plugin.dylib",
                "rdna4-gfx1201",
            )
        with self.assertRaises(qs.QuicksilverError):
            qs.PluginRegistry.load_plugin_for_endpoint(
                "/nonexistent/quicksilver/libmissing_plugin.dylib",
                "../invalid",
            )
        with self.assertRaises(qs.QuicksilverError):
            qs.PluginRegistry.unregister_op("py.test.does_not_exist")
        with self.assertRaises(ValueError):
            qs.is_backend_loaded(300)


if __name__ == "__main__":
    unittest.main()
