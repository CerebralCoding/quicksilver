// swift-tools-version: 5.9
// Quicksilver SwiftPM bindings wrapping the versioned C ABI (`../../include/quicksilver.h`).
//
// Build/test against a locally built `libquicksilver.dylib`:
//   zig build lib -Doptimize=ReleaseFast
//   swift test --package-path bindings/swift -Xlinker -L../../zig-out/lib -Xlinker -rpath -Xlinker ../../zig-out/lib

import PackageDescription

let package = Package(
    name: "Quicksilver",
    platforms: [
        .macOS(.v13),
    ],
    products: [
        .library(
            name: "QuicksilverSwift",
            targets: ["Quicksilver"]
        ),
    ],
    targets: [
        .systemLibrary(
            name: "CQuicksilver",
            path: "Sources/CQuicksilver"
        ),
        .target(
            name: "Quicksilver",
            dependencies: ["CQuicksilver"],
            path: "Sources/Quicksilver",
            linkerSettings: [
                .linkedLibrary("quicksilver"),
            ]
        ),
        .testTarget(
            name: "QuicksilverTests",
            dependencies: ["Quicksilver"],
            path: "Tests/QuicksilverTests"
        ),
    ]
)
