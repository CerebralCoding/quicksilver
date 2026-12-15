import CQuicksilver
import XCTest
@testable import Quicksilver

final class QuicksilverTests: XCTestCase {
    override func tearDown() {
        PluginRegistry.unloadAll()
        super.tearDown()
    }

    func testStructABISizes() {
        XCTAssertEqual(MemoryLayout<QsTensorView>.size, 136)
        XCTAssertEqual(MemoryLayout<QsOpContext>.size, 96)
        XCTAssertEqual(MemoryLayout<QsOpDesc>.size, 56)
    }

    func testVersionAndABI() throws {
        try QuicksilverRuntime.verifyABI()
        XCTAssertEqual(QuicksilverRuntime.abiVersion, 1)
        XCTAssertEqual(QuicksilverRuntime.version, "0.1.0")
    }

    func testBackendDiscovery() {
        XCTAssertEqual(BackendKind.metal.rawValue, 0)
        XCTAssertEqual(BackendKind.cuda.rawValue, 1)
        XCTAssertEqual(BackendKind.hip.rawValue, 2)
        XCTAssertEqual(BackendKind.rdna4HSA.rawValue, 3)

        let count = QuicksilverRuntime.discoverBackends()
        XCTAssertGreaterThanOrEqual(count, 0)
        for kind in BackendKind.allCases {
            _ = QuicksilverRuntime.isBackendLoaded(kind)
            _ = QuicksilverRuntime.backendName(kind)
        }
    }

    func testReplayGraphLifecycle() throws {
        let graph = try ReplayGraph()
        XCTAssertEqual(graph.cmdCount, 0)
        graph.close()
        graph.close() // idempotent
        XCTAssertNil(graph.rawHandle)
    }

    func testPluginRegistryQueriesAndErrors() {
        XCTAssertEqual(PluginRegistry.pluginCount, 0)
        XCTAssertEqual(PluginRegistry.opCount, 0)
        XCTAssertEqual(PluginRegistry.listOps(), [])
        XCTAssertFalse(PluginRegistry.hasOp("swift.test.missing"))

        XCTAssertThrowsError(try PluginRegistry.loadPlugin(at: "/nonexistent/plugin.dylib"))
        XCTAssertThrowsError(
            try PluginRegistry.loadPlugin(at: "/nonexistent/plugin.dylib", entrypoint: "qs_plugin_init_rdna4")
        )
        XCTAssertThrowsError(
            try PluginRegistry.loadPlugin(
                at: "/nonexistent/plugin.dylib",
                entrypoint: "qs_plugin_init_metal",
                shutdownSymbol: "qs_plugin_shutdown_metal"
            )
        )
        XCTAssertThrowsError(
            try PluginRegistry.loadPlugin(at: "/nonexistent/plugin.dylib", for: .rdna4HSA)
        )
        XCTAssertThrowsError(
            try PluginRegistry.loadPlugin(at: "/nonexistent/plugin.dylib", endpoint: "rdna4-gfx1201")
        )
        XCTAssertThrowsError(
            try PluginRegistry.loadPlugin(at: "/nonexistent/plugin.dylib", endpoint: "../invalid")
        )
        XCTAssertThrowsError(try QuicksilverRuntime.loadBackend(at: "/nonexistent/backend.dylib"))
    }
}
