# Frontend snapshots

QuickLean builds offline from the Zig sources and jq filters here.
The files in each subdirectory are copied from the corresponding revision,
excluding the repository README. Update by reviewing the new revision,
copying its library, filters, compiler driver and category modules with their
tests, updating these pins and running both plugin suites and the QuickLean
mutation gate.

- [ziglean](https://github.com/davidtai/ziglean/tree/d6f691f117317a10ecca75692d21c936561dec1c)
- [metalean](https://github.com/davidtai/metalean/tree/01b6265685a36c69fafcce01f0c82cec47cb2cc8)
