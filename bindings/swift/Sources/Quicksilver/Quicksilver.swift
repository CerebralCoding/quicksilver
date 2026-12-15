import CQuicksilver
import Foundation

/// GPU backend kind matching `QsBackendKind` in `quicksilver_ext.h`.
public enum BackendKind: Int32, CaseIterable, Sendable {
    case metal = 0
    case cuda = 1
    case hip = 2
    case rdna4HSA = 3
}

/// Errors thrown by the Quicksilver Swift wrapper when a C ABI call fails.
public enum QuicksilverError: Error, LocalizedError, Equatable, Sendable {
    case abiMismatch(expected: UInt32, actual: UInt32)
    case backendInitFailed(BackendKind, message: String)
    case backendLoadFailed(path: String, message: String)
    case allocationFailed(String)
    case pluginLoadFailed(path: String, message: String)
    case invalidState(String)

    public var errorDescription: String? {
        switch self {
        case let .abiMismatch(expected, actual):
            return "Quicksilver C ABI mismatch: expected v\(expected), runtime reports v\(actual)"
        case let .backendInitFailed(kind, message):
            return message.isEmpty
                ? "Failed to initialize Quicksilver backend \(kind)"
                : "Failed to initialize Quicksilver backend \(kind): \(message)"
        case let .backendLoadFailed(path, message):
            return message.isEmpty
                ? "Failed to load Quicksilver backend extension at '\(path)'"
                : "Failed to load Quicksilver backend extension at '\(path)': \(message)"
        case let .allocationFailed(detail):
            return detail
        case let .pluginLoadFailed(path, message):
            return message.isEmpty
                ? "Failed to load Quicksilver plugin at '\(path)'"
                : "Failed to load Quicksilver plugin at '\(path)': \(message)"
        case let .invalidState(detail):
            return detail
        }
    }
}

/// Top-level runtime queries, backend selection, and modular backend discovery.
public enum QuicksilverRuntime {
    /// Expected C ABI version compiled from `quicksilver.h`.
    public static let expectedABIVersion: UInt32 = UInt32(QUICKSILVER_ABI_VERSION)

    /// Runtime C ABI version reported by `libquicksilver`.
    public static var abiVersion: UInt32 {
        qs_abi_version()
    }

    /// Semantic version string reported by `libquicksilver`.
    public static var version: String {
        guard let cstr = qs_version_string() else { return "" }
        return String(cString: cstr)
    }

    /// Last error message recorded by `libquicksilver`.
    public static var lastError: String {
        guard let cstr = qs_ext_last_error() else { return "" }
        return String(cString: cstr)
    }

    /// Verify that the linked `libquicksilver` matches the header ABI version.
    public static func verifyABI() throws {
        let actual = abiVersion
        guard actual == expectedABIVersion else {
            throw QuicksilverError.abiMismatch(expected: expectedABIVersion, actual: actual)
        }
    }

    /// Select and initialize the active GPU backend.
    public static func initBackend(_ kind: BackendKind) throws {
        let rc = qs_ext_init_backend(kind.rawValue)
        guard rc == 0 else {
            throw QuicksilverError.backendInitFailed(kind, message: lastError)
        }
    }

    /// Shut down the active backend and unload all plugins.
    public static func shutdown() {
        qs_ext_shutdown()
    }

    /// Dynamically load a modular GPU backend extension (`.dylib` / `.so`).
    public static func loadBackend(at path: String) throws {
        let rc = path.withCString { qs_backend_load($0) }
        guard rc == 0 else {
            throw QuicksilverError.backendLoadFailed(path: path, message: lastError)
        }
    }

    /// Discover and load backend extensions from `QUICKSILVER_BACKEND_PATH` and `.quickpack/backends`.
    @discardableResult
    public static func discoverBackends() -> Int {
        Int(qs_backend_discover())
    }

    /// Returns `true` if a modular backend extension for `kind` is loaded.
    public static func isBackendLoaded(_ kind: BackendKind) -> Bool {
        qs_backend_is_loaded(UInt8(kind.rawValue)) != 0
    }

    /// Returns the name of the loaded backend extension for `kind`, or `nil` if not loaded.
    public static func backendName(_ kind: BackendKind) -> String? {
        guard let cstr = qs_backend_name(UInt8(kind.rawValue)) else { return nil }
        return String(cString: cstr)
    }
}

/// Static 256-byte-aligned bump-pointer scratch arena with safe ARC `deinit` cleanup.
public final class Arena {
    private var handle: UnsafeMutableRawPointer?

    public init(capacityBytes: Int) throws {
        guard capacityBytes > 0 else {
            throw QuicksilverError.allocationFailed("Arena capacityBytes must be > 0")
        }
        guard let raw = qs_ext_arena_create(capacityBytes) else {
            let detail = QuicksilverRuntime.lastError
            let msg = detail.isEmpty
                ? "Failed to allocate Arena of \(capacityBytes) bytes"
                : "Failed to allocate Arena of \(capacityBytes) bytes: \(detail)"
            throw QuicksilverError.allocationFailed(msg)
        }
        self.handle = raw
    }

    deinit {
        close()
    }

    /// Explicitly destroy the underlying native arena (idempotent; also called by `deinit`).
    public func close() {
        if let h = handle {
            handle = nil
            qs_ext_arena_destroy(h)
        }
    }

    /// Reset the arena bump pointer to zero without freeing backing memory.
    public func reset() {
        guard let h = handle else { return }
        qs_ext_arena_reset(h)
    }

    /// Current allocated bytes in the arena.
    public var used: Int {
        guard let h = handle else { return 0 }
        return Int(qs_ext_arena_used(h))
    }

    /// Peak allocated bytes observed in the arena.
    public var highWater: Int {
        guard let h = handle else { return 0 }
        return Int(qs_ext_arena_high_water(h))
    }

    /// Underlying opaque C handle, or `nil` if closed.
    public var rawHandle: UnsafeMutableRawPointer? {
        handle
    }
}

/// Zero-allocation command-buffer replay graph with safe ARC `deinit` cleanup.
public final class ReplayGraph {
    private var handle: UnsafeMutableRawPointer?

    public init() throws {
        guard let raw = qs_ext_graph_create() else {
            let detail = QuicksilverRuntime.lastError
            let msg = detail.isEmpty
                ? "Failed to create ReplayGraph"
                : "Failed to create ReplayGraph: \(detail)"
            throw QuicksilverError.allocationFailed(msg)
        }
        self.handle = raw
    }

    deinit {
        close()
    }

    /// Explicitly destroy the underlying native replay graph (idempotent; also called by `deinit`).
    public func close() {
        if let h = handle {
            handle = nil
            qs_ext_graph_destroy(h)
        }
    }

    /// Number of recorded commands in this graph.
    public var cmdCount: Int {
        guard let h = handle else { return 0 }
        return Int(qs_ext_graph_cmd_count(h))
    }

    /// Underlying opaque C handle, or `nil` if closed.
    public var rawHandle: UnsafeMutableRawPointer? {
        handle
    }
}

/// Interface to the global Quicksilver dynamic plugin and custom-op registry.
public enum PluginRegistry {
    /// Load a dynamic plugin shared library (`.dylib` / `.so`).
    public static func loadPlugin(at path: String) throws {
        let rc = path.withCString { qs_ext_load_plugin($0) }
        guard rc == 0 else {
            throw QuicksilverError.pluginLoadFailed(path: path, message: QuicksilverRuntime.lastError)
        }
    }

    /// Load a dynamic plugin shared library using an explicit init symbol (and optional shutdown symbol).
    public static func loadPlugin(
        at path: String,
        entrypoint initSymbol: String,
        shutdownSymbol: String? = nil
    ) throws {
        let rc: Int32 = path.withCString { pathC in
            initSymbol.withCString { initC in
                if let shutdownSymbol {
                    return shutdownSymbol.withCString { shutC in
                        qs_ext_load_plugin_entrypoint(pathC, initC, shutC)
                    }
                } else {
                    return qs_ext_load_plugin_entrypoint(pathC, initC, nil)
                }
            }
        }
        guard rc == 0 else {
            throw QuicksilverError.pluginLoadFailed(path: path, message: QuicksilverRuntime.lastError)
        }
    }

    /// Load a dynamic plugin trying `qs_plugin_init_<backend>` (`metal`, `cuda`, `hip`, `rdna4`),
    /// falling back to `qs_plugin_init`.
    public static func loadPlugin(at path: String, for backend: BackendKind) throws {
        let rc = path.withCString { qs_ext_load_plugin_for_backend($0, backend.rawValue) }
        guard rc == 0 else {
            throw QuicksilverError.pluginLoadFailed(path: path, message: QuicksilverRuntime.lastError)
        }
    }

    /// Load a dynamic plugin using hierarchical endpoint resolution
    /// (e.g. `"rdna4-gfx1201"` -> `qs_plugin_init_rdna4_gfx1201` -> `qs_plugin_init_rdna4` -> `qs_plugin_init`).
    public static func loadPlugin(at path: String, endpoint: String) throws {
        let rc = path.withCString { pathC in
            endpoint.withCString { epC in
                qs_ext_load_plugin_for_endpoint(pathC, epC)
            }
        }
        guard rc == 0 else {
            throw QuicksilverError.pluginLoadFailed(path: path, message: QuicksilverRuntime.lastError)
        }
    }

    /// Load all plugins from a directory and return the count loaded.
    @discardableResult
    public static func loadPlugins(inDirectory dirPath: String) -> Int {
        Int(dirPath.withCString { qs_ext_load_plugins_dir($0) })
    }

    /// Load plugins from `QUICKSILVER_PLUGIN_PATH` and return the count loaded.
    @discardableResult
    public static func loadPluginsFromEnv() -> Int {
        Int(qs_ext_load_plugins_env())
    }

    /// Number of currently loaded dynamic plugins.
    public static var pluginCount: Int {
        Int(qs_ext_plugin_count())
    }

    /// Number of currently registered custom ops.
    public static var opCount: Int {
        Int(qs_ext_op_count())
    }

    /// Returns `true` if a custom op named `name` is registered.
    public static func hasOp(_ name: String) -> Bool {
        name.withCString { qs_ext_has_op($0) }
    }

    /// Returns the list of all currently registered custom op names.
    public static func listOps() -> [String] {
        let count = opCount
        guard count > 0 else { return [] }
        var ptrs = [UnsafePointer<CChar>?](repeating: nil, count: count)
        let written = ptrs.withUnsafeMutableBufferPointer { buf -> Int in
            Int(qs_ext_list_ops(buf.baseAddress, buf.count))
        }
        var names: [String] = []
        names.reserveCapacity(written)
        for i in 0..<min(written, ptrs.count) {
            if let cstr = ptrs[i] {
                names.append(String(cString: cstr))
            }
        }
        return names
    }

    /// Unregister all custom ops and unload all dynamic plugins in LIFO order.
    public static func unloadAll() {
        qs_ext_unload_plugins()
    }
}
