#!/usr/bin/env bash
# Usage: QPK_RELEASE_KEY=/trusted/publisher.pem scripts/install-qpk.sh --version 0.6.0 [--from-source]
# Obtain the RSA public key independently from the release administrator.
# --release-dir DIR uses an offline copy of the same signed release.
set -euo pipefail
exec python3 -I - "$@" <<'PY'
import argparse, fcntl, hashlib, json, os, platform, re, shutil, subprocess, tarfile, tempfile
from pathlib import Path

parser = argparse.ArgumentParser(allow_abbrev=False)
parser.add_argument('--version', required=True)
parser.add_argument('--release-dir', type=Path)
parser.add_argument('--from-source', action='store_true')
args = parser.parse_args()
version = args.version
if not re.fullmatch(r'[0-9]+\.[0-9]+\.[0-9]+', version):
    parser.error('expected --version X.Y.Z')
target = platform.system().lower() + '-' + {'aarch64':'arm64'}.get(platform.machine(), platform.machine())
if target not in ('darwin-arm64', 'linux-arm64', 'linux-x86_64'):
    parser.error('unsupported platform ' + target)
key = Path(os.getenv('QPK_RELEASE_KEY') or Path.home()/'.config/qpk/release.pem')
if not key.is_file():
    parser.error('set QPK_RELEASE_KEY to an independently trusted publisher public PEM')
dest = Path(os.getenv('QPK_INSTALL_DIR') or Path.home()/'.local/bin').resolve()
repo = 'quicksilver-ai/quicksilver'
tag = 'qpk-v' + version
tools = ('qpk', 'quickdevice')
zig_version = '0.17.1'

def fetch(name):
    path = stage/name
    if args.release_dir:
        shutil.copyfile(args.release_dir/name, path)
    else:
        url = f'https://github.com/{repo}/releases/download/{tag}/{name}'
        subprocess.run(['curl','-q','-fsSL','--proto','=https','--retry','2','-o',path,url], check=True)
    return path

def verified(name):
    path = fetch(name)
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    if hashes.get(name) != digest.hexdigest():
        raise SystemExit('missing or incorrect checksum for ' + name)
    return path

def unpack(archive, root):
    root.mkdir()
    with tarfile.open(archive, 'r:gz') as tar:
        for member in tar:
            path = root/member.name
            if Path(member.name).is_absolute() or '..' in Path(member.name).parts:
                raise SystemExit('unsafe archive path')
            if not args.from_source and member.name not in tools:
                raise SystemExit('unexpected binary archive member')
            if member.isdir():
                path.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                path.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as src, path.open('xb') as out:
                    shutil.copyfileobj(src, out)
                path.chmod(0o755 if member.mode & 0o111 else 0o644)
            else:
                raise SystemExit('unsupported archive entry ' + member.name)

def require_native(path):
    # Reject foreign binaries even on hosts with transparent emulation.
    if path.is_symlink() or not path.is_file():
        raise SystemExit('missing regular executable ' + path.name)
    with path.open('rb') as stream:
        header = stream.read(20)
    if target == 'darwin-arm64':
        valid = header[:8] == bytes.fromhex('cffaedfe 0c000001')
    else:
        machine = 183 if target == 'linux-arm64' else 62
        valid = (header[:6] == bytes.fromhex('7f454c46 0201') and
                 header[18:20] == machine.to_bytes(2, 'little'))
    if not valid:
        raise SystemExit('wrong architecture for ' + path.name + ', expected ' + target)

def activate():
    # Serialize writers and retain the previous pair until both renames succeed.
    with (dest/'.qpk-install.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        replaced = []
        try:
            for tool in reversed(tools):
                path = dest/tool
                backup = stage/('old-' + tool)
                if path.is_symlink():
                    backup.symlink_to(os.readlink(path))
                elif path.exists():
                    if not path.is_file():
                        raise SystemExit('invalid destination ' + str(path))
                    os.link(path, backup)
                os.replace(binaries/tool, path)
                replaced.append((path, backup))
        except BaseException:
            for path, backup in reversed(replaced):
                if os.path.lexists(backup):
                    os.replace(backup, path)
                else:
                    path.unlink()
            raise

dest.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(prefix='.qpk-', dir=dest) as tmp:
    stage = Path(tmp)
    sums = fetch('SHA256SUMS')
    subprocess.run(['openssl','dgst','-sha256','-verify',key,'-signature',
                    fetch('SHA256SUMS.sig'),sums], check=True)
    hashes = {}
    for line in sums.read_text().splitlines():
        digest, name = line.split('  ')
        if name in hashes or not re.fullmatch('[0-9a-f]{64}', digest):
            raise SystemExit('invalid checksum manifest')
        hashes[name] = digest
    proof = json.loads(verified('provenance.json').read_text())
    if (proof['repository'], proof['tag'], proof['zig']) != (repo, tag, zig_version):
        raise SystemExit('release provenance mismatch')
    flavor = 'source' if args.from_source else target
    archive = verified(f'qpk-{version}-{flavor}.tar.gz')
    binaries = stage/'bin'
    if args.from_source:
        zig = shutil.which(os.getenv('ZIG', 'zig'))
        if not zig or subprocess.check_output([zig,'version'], text=True).strip() != zig_version:
            raise SystemExit('source install requires Zig ' + zig_version)
        source = stage/'source'
        unpack(archive, source)
        subprocess.run([os.path.abspath(zig),'build', 'qpk','quickdevice','-Doptimize=ReleaseFast',
                        '--prefix',stage], cwd=source, check=True)
    else:
        unpack(archive, binaries)
    for tool in tools:
        require_native(binaries/tool)
    for tool in tools:
        result = subprocess.check_output([binaries/tool,'--version'], stderr=subprocess.STDOUT, text=True)
        expected = version if tool == 'qpk' else proof['quickdevice']
        if result.split()[:2] != [tool, expected]:
            raise SystemExit('wrong version for ' + tool)
    profile = subprocess.check_output([binaries/'quickdevice','probe','--no-overlay','--no-metal','--json'])
    data = json.loads(profile)
    host_os, arch = target.split('-')
    if (not isinstance(data, dict) or data.get('schema_version') != 1 or
            data.get('os') != {'darwin':'macos', 'linux':'linux'}[host_os] or
            data.get('arch') != arch or data.get('provenance', {}).get('arch') != 'host'):
        raise SystemExit('invalid device profile')
    activate()
print(f'Installed qpk {version} and quickdevice in {dest}')
PY
