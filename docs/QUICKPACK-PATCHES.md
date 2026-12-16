# Patch a dependency

For a small change to one file, start from a verified install. Run these commands from the project directory, substituting the dependency name and its relative file path.

```sh
qpk install demo
qpk patch edit demo src/value.txt
# Edit patches/demo/src/value.txt in your editor.
qpk patch list demo
qpk install demo
qpk verify
```

Commit the file in `patches/`, `quickpack.yaml` and `quickpack.lock` together. Repeating the edit command preserves your edits. To refresh the replacement, edit that same file and reinstall. A replacement supplies the entire file and can mask changes upstream. Review it against the new version when upgrading.

For changes that must fail when the original lines change, save a unified diff with paths relative to the dependency root and run `qpk patch add demo fixes.patch`. Reinstall and verify as above. Patches apply in manifest order. If context changes, regenerate the diff against the new source and reinstall.

Use `qpk patch remove demo patches/demo/src/value.txt` or `qpk patch remove demo fixes.patch` and reinstall to undo a registration. The patch file stays on disk. Commands modify the project manifest through the normal YAML serializer, which may reformat it. Inspect the diff before committing.
