# Compiler AST extraction

Use Zig 0.17.1 std.zig.Ast and the Apple Metal compiler's Clang JSON dump. A Zig executable selects declarations, traverses expression trees and writes Lean definitions checked against independent contracts. LLDB depends on symbol files and may omit bodies. A generic C++ parser loses Metal-specific attributes, overloads and casts.

Fail on ambiguous nodes, new operations and unsupported casts. Preserve source fingerprints for control flow and indexing outside the interpreted subset. Mutation tests must compile changed sources and fail at the intended theorem. Keep the standalone Lean check usable with previously generated artifacts on hosts without Metal, with a separate required macOS extraction gate.
