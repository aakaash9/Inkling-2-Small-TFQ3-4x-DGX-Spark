#!/usr/bin/env python3
"""Prepare native tensor-parallel views from the published Inkling quant."""
import argparse
import ctypes
import ctypes.util
import fcntl
import hashlib
import json
import mmap
import os
import re
import stat
import shutil
import struct
import subprocess
import sys
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

REPO = "aakaashj/Inkling-2-Small-TFQ3-4bit"
REVISION = "3b962683178e8b6dddcf8fb9f6876c4544c27550"
VIEW = Path(__file__).resolve().parent / "view"
DENSE_SHARD = "dense-source/model-00002-of-00004.safetensors"
DERISKED_REPO = "aakaashj/Inkling-2-Small-Derisked-TFQ3-4bit"
DERISKED_REVISION = "3f712d11fd95755d3a10c2f9efc765535183d8e8"
PREVIOUS_DERISKED_REPO = "aakaashj/Inkling-2-Small-Derisked-TFQ-Balanced"
PREVIOUS_DERISKED_REVISION = "9f89523f058793c2108cd44b191368aa93f50e29"
DERISKED_SHA = "eb56a011c4e2ab425db9f691dccd376e9a1fe7cc73c32b07a10967c6e46d47f1"
MODEL = "normal"
WORLD, EXPERTS, HIDDEN, INTER = 4, 384, 4608, 2304
COUNT = EXPERTS // WORLD
WORDS, SCALES = HIDDEN * INTER // 8, HIDDEN * INTER // 16384
HEADER, META = struct.Struct("<8I10Q32s"), struct.Struct("<IIQQQIIIfffII")
ALIGN, CHUNK = 16384, 8 << 20
# Pinned Hub objects: LFS SHA-256, or Git blob SHA-1 for small Git files.
COMMON = {
    "auxiliary/config.json": (2775, "63e9a9971862337e2dfc14e124b4497dc712c405"),
    "auxiliary/dspark-fold.safetensors": (103326664, "c4f4409dc15370e7fd62dcc8cf78321120a178c0a38c903d12eebf6ba02f122c"),
    "auxiliary/mtp.safetensors": (3423429800, "3b265640ec84ba66e928a2844c4c022c94be731336b0f63755a20a247bfd2a36"),
    "chat_template.jinja": (6868, "cae99e08917fe3d9ff21551a7c9a835981c69032"),
    "checkpoint.json": (1658, "bb1fab8a5d9c0cb5d04461669ed5e23c07980560"),
    "config.json": (2775, "63e9a9971862337e2dfc14e124b4497dc712c405"),
    "dense-source/model-00001-of-00004.safetensors": (4255919992, "5001aa83fef75ba4d4eadcbc879a3e3d9c46887f1f3f3b6d613bab81e45302f0"),
    "dense-source/model-00002-of-00004.safetensors": (4267145888, "255562f2a15cbbf4a3f2d5b041f02ccbe00bcd4cea0ca5b7d1ccc7c843fdf3fd"),
    "dense-source/model-00003-of-00004.safetensors": (2934691408, "c4290b4b71eb3918a1177a32d8e37026a8fe8308ea9741d88da99ec9468ddfbd"),
    "dense-source/model-00004-of-00004.safetensors": (2508076152, "b239a03719defbddc1d4dbb027d624547ecbf164c8a124c0607a3900304e3b86"),
    "dense-source/model.safetensors.index.json": (120327, "8b755ed197084391c17be18aae1b5b1fd1e29d9d"),
    "generation_config.json": (55, "c5850e4f91769c35cca64603e54f60f1e8567de1"),
    "processor_config.json": (394, "b26765bfb2af51c902bc0222d1282075aff65466"),
    "pw_v3_tables.bin": (16384, "956c7abe5d400f302eaf8a2e9d0da50ee18f90d302de786cf6b2ec4905358bb7"),
    "special_tokens_map.json": (529, "e4fe9735b528be1c630eb832d655fc8c4c2c309f"),
    "tiktoken/tokenizer.model": (3386494, "f170372dd655728909228220d77cf6b8104a59f38a91262a7d2c4027906ec0d8"),
    "tokenizer.json": (26178678, "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"),
    "tokenizer_config.json": (13235, "abf8fb60451e6c33d2cfa3c4dfab9f8c1e7516aa"),
}
LAYER_HASHES = (
    "8f543a604b66709155c7b3706e4968ccb9d9fb9b64863de7a6529bd0ae59e84a",
    "4b6f16c98da7f80f4c2cfcf0764227139039ce9758e9dbbe73bde37c986401b7",
    "141e9dbe237f16cc1403d5e721a8b21514dae6975df8b4928d5a6ccc5eef7bdf",
    "e693d1128ce695df4a9d0fd5b90745c14767b808331b0dd23e239662ba09edd5",
    "03cf95dea6d26edbf58002107272e5ca0728274bde2d764ea40ee8e0ca115ae6",
    "83f00a086f86bd77478e676276b5c7b84ff84807f1a91e57d722a05e926b1f53",
    "b5d1278e2b2cca8ee32e377cbb16f13aa9c542316a25bf64e543b93e858a434b",
    "a2b59eddcd1f224ad388f84ab3575912f1e8f19a5a4423208c919c62b3d69239",
    "4cc52029b3791bdaf2d6216d40ca783428a3ab84887c79ec1bccaeb7ae7d15c5",
    "8c1cef8ba40ee09db39b4c2b1fe541ad8e4be78646aeae69bd64430c2a613bc0",
    "95d9bbc1eee496630234c462b2e0cbbc2609c56d530e9606781669a2b24458fe",
    "b8220131037193bb7ea71a967cc249f5934f443c74904eb84b9055496bfdfbdf",
    "15ac026c9390d7b34125bc8bd89cac051fd84e850f0a3dbe39b35cf9f858ed05",
    "e6925276454d767a2d5e798653b9c370a934c7489da5b8c4563771daf2a44de7",
    "2090f34d686927f8951a7e9397db954b6f06997ba485d50873c1cb8ae804e203",
    "1e5e8d2b21d821dd54fa7a69583e5c20a3e78c631391e69fed9c50f76ec8caf2",
    "f2530f73fcd1c389df6b34379f7b3e241d0b8361404d790d7ac8669d2ac9d627",
    "76d3b8a20f91bcd0c8c0a1ab662af91f714ad94982ab0a00b89b64b5f2217726",
    "08a34fb43e19aeeca7ea5fcbe0de04296d562a6b8156bfacec84495b07085e8b",
    "015a6cfb6d7c4f698949bd3cd565977df7aaeeb113ed6e5580aff68219daa61a",
    "39b442884257cbdf3e1569857dd0e1fc3a82f1da0e6dc1237182d4dd57b7c132",
    "64de5374dff229f50f9ebc49611b5ae58f148656a948a394d1012f741e00dbad",
    "f49d8d544c6ff2e335b73d62901a15dcecaf8ff95b6bca5bee6a736c0bae3a34",
    "1c1dfc8fe71d2d349b5c1ce0ff98213553a61819176e7f48c7e02da22de85986",
    "8a4d66257e0c13d49a1c73eec1021abdf98cbed0004c681ffbc6d781f2e15aa1",
    "a212c7a94daffe57642a2388c7ea2f4413abf03bb96f8adae44183d566c5dfc8",
    "5db487167d8780237b2382cce7261827b2da09e3033e0422d47fcac63f578148",
    "ba95843d225722abe9d6f808042f56c5f1dad258a78053f646388134d62bcdc4",
    "b5df89cd23062fcf4442fa534f4b5e2d78a11659d808bf63fee5b6130f87b28a",
    "bf41cd12929d95103968b1c74e1d46f91fb373495a242e882fc2de8025ca71b3",
    "f12d6ccfeb131461069cffb50b8767b3c07862548992bbd4b6f5765c9f8fc097",
    "73be8d81e863cb3b4efb39e3f779c6a8211a87d40165ae31ca6b36b7c22c01a5",
    "feaa8f8643110de28e393ecb9ed9102adf44ee602041e1d7edcb37cc42379ae1",
    "43f77f850f88316fcfcaa2039135dade57b915457714398fa99869c6602b324c",
    "469140793b4a8e1a31a0c5453e0df15b8fa2e16837fddb7506f8ca30e179f9ee",
    "e3fca7f48191df92f0949439a29558f89c8aa40534af45ec42c247ab10025a1e",
    "c56c6f7a259d9c0398802d6991cf4d7f0ead128f9badd05c153159d9fb847c83",
    "811ce5a508243c4bd8301ba79fe1f33614735bcf36cc8911384441cc719e40f0",
    "6c93f232ce8d7155d882273a608d2c725dcd91b6e965cb9974ecda9266b56df6",
    "adbd0a9d7022318c8d4d9cecd740fe29bdb894895e1170d61937a5c2f46df298",
    "06302a4c61560e89c68b438c4921e6076f4d6b6216e6256a882819f97daaa41d",
    "1ccdac1e1e757b5289fb66ccd6cf223b5bd19be9c4ebd5d2194256d9684cfe99",
    "8fb05f8a3f20e21fd53d2a4aeb2b6f16acdd06aa8ad1970dbb3cd7395db8cc25",
    "6cee949017bab11b8f5241d3dd8663fb5d5d0c5bec1a318c6d6553ab9ee16df9",
    "93454523de624e14cbddf69d63e99594d06e203e4cd8113bf7aff01a99e752e7",
    "bd29fe7338ddcf6c5cc43d869b1fd0a5f2c6e180f3d5efa54556c0b7798f3d7e",
    "2c7fb4423a53a1e0b288e812d42e62a88276167006a8679b21ae70c685f02133",
    "3f981d9e9343d3c4f0f67392d44f239520c6fa75c8c886b4c81c39aa3767b49b",
)
LAYERS = {f"layer_{i:02d}.tffpw": (6116835328, digest) for i, digest in enumerate(LAYER_HASHES)}
NORMAL_COMMON = COMMON


def dense_sha256(model):
    return {"normal": NORMAL_COMMON[DENSE_SHARD][1], "derisked": DERISKED_SHA}[model]


def select_model(model):
    global MODEL, COMMON
    MODEL = model
    COMMON = dict(NORMAL_COMMON)
    COMMON[DENSE_SHARD] = (NORMAL_COMMON[DENSE_SHARD][0], dense_sha256(model))


def is_derisked_shard(name):
    return MODEL == "derisked" and name == DENSE_SHARD


def model_view():
    return VIEW if MODEL == "normal" else VIEW.with_name("view-derisked")


def hub_cache():
    home = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache")) / "huggingface"
    home = Path(os.getenv("HF_HOME", home)).expanduser()
    return Path(os.getenv("HF_HUB_CACHE", os.getenv("HUGGINGFACE_HUB_CACHE", home / "hub"))).expanduser().resolve()


def snapshot(repo=REPO, revision=REVISION):
    return hub_cache() / ("models--" + repo.replace("/", "--")) / "snapshots" / revision


def blob_directory(name):
    repo = DERISKED_REPO if is_derisked_shard(name) else REPO
    return hub_cache() / ("models--" + repo.replace("/", "--")) / "blobs"


def older_cache_object(roots, names, expected, state):
    # Other revisions and unreferenced blobs may use opaque Xet filenames.
    base = hub_cache()
    size, digest = expected

    def candidates():
        for root in roots:
            for sibling in sorted(root.parent.glob("*")):
                if sibling != root and re.fullmatch("[0-9a-f]{40}", sibling.name):
                    for name in names:
                        yield sibling / name
        for root in roots:
            for blob in (root.parent.parent / "blobs").glob("*"):
                if not blob.name.startswith(".") and not blob.name.endswith(".incomplete"):
                    yield blob

    seen = set()
    key = digest if is_derisked_shard(names[0]) else names[0]
    for candidate in candidates():
        path = candidate.resolve()
        if not path.is_relative_to(base):
            raise ValueError(f"Hub cache file resolves outside the cache: {path}")
        if path in seen or not path.is_file() or path.stat().st_size != size:
            continue
        seen.add(path)
        identity = tuple(stamp(path))
        if state is not None and state["cache"].get(key) == list(identity):
            return path
        if cached_digest(path, identity, len(digest)) == digest:
            if state is not None:
                state["cache"][key] = list(identity)
            return path
    return None


def cached_object(name, expected, state=None):
    base = hub_cache()
    size, digest = expected
    view_path = model_view() / name
    if view_path.is_symlink():
        current = view_path.resolve()
        if current.is_relative_to(base) and current.is_file():
            if current.name == digest:
                return current
            if state is not None:
                return verify_object(current, name, expected, state)
    derivatives = (snapshot(DERISKED_REPO, DERISKED_REVISION),
                   snapshot(PREVIOUS_DERISKED_REPO, PREVIOUS_DERISKED_REVISION))
    if name == DENSE_SHARD:
        roots = derivatives if is_derisked_shard(name) else (snapshot(),)
    else:
        roots = (snapshot(), *derivatives)
    # The shared files are byte-identical in both pinned releases. Prefer
    # the original filename, then try another name for the same Git object.
    aliases = [alias for alias, pin in COMMON.items() if alias != name and pin == expected]
    for candidate in [name, *aliases]:
        for root in roots:
            path = root / candidate
            if path.is_file():
                if not path.resolve().is_relative_to(base):
                    raise ValueError(f"Hub snapshot file resolves outside the cache: {path}")
                return path
    # The Hub stores identical blobs separately by repository. An already-cached
    # MTP or tokenizer can be read in place; no need to copy it into a second repo.
    for path in base.glob(f"models--*/blobs/{digest}"):
        if path.is_file() and path.stat().st_size == size:
            return path
    return older_cache_object(roots, [name, *aliases], expected, state)


def fetch_missing(files, offline, state):
    missing = [name for name, expected in files.items() if cached_object(name, expected, state) is None]
    if not missing:
        return
    if offline or os.getenv("HF_HUB_OFFLINE", "").upper() in {"1", "YES", "TRUE", "ON"}:
        raise ValueError(f"{len(missing)} required objects absent from the pinned offline cache; first: {missing[0]}")
    repo, revision = (DERISKED_REPO, DERISKED_REVISION) if MODEL == "derisked" else (REPO, REVISION)
    download(repo, revision, missing)


def download(repo, revision, files):
    executable = shutil.which("hf")
    if not executable:
        # Noninteractive SSH commonly omits the official user's CLI installation from PATH.
        user_cli = Path.home() / ".local/bin/hf"
        if user_cli.is_file() and os.access(user_cli, os.X_OK):
            executable = str(user_cli)
    if executable:
        subprocess.run([executable, "download", repo, *files, "--revision", revision,
                        "--cache-dir", str(hub_cache())], check=True)
    else:
        try:
            from huggingface_hub import snapshot_download
        except ImportError:
            raise ValueError("Install the Hugging Face hf CLI or huggingface_hub to download missing assets.") from None
        snapshot_download(repo, revision=revision, cache_dir=str(hub_cache()), allow_patterns=files)


def file_identity(st):
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def stamp(path):
    return file_identity(path.stat())


def file_digest(path, digest):
    with path.open("rb") as fp:
        while block := fp.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def object_digest(size, digest_length):
    return hashlib.sha256() if digest_length == 64 else hashlib.sha1(f"blob {size}\0".encode())


@lru_cache(maxsize=512)
def cached_digest(path, identity, digest_length):
    # Same-size expert files can appear as anonymous blobs. Read each candidate
    # only once per process, even when checking all 48 layers.
    result = file_digest(path, object_digest(identity[2], digest_length))
    if tuple(stamp(path)) != identity:
        raise ValueError(f"Hub file changed during validation: {path}")
    return result


def verify_object(path, name, expected, state):
    if path is None or not path.resolve().is_relative_to(hub_cache()):
        raise ValueError(f"Missing or externally linked Hub object: {name}")
    size, digest = expected
    fingerprint = stamp(path)
    if fingerprint[2] != size:
        raise ValueError(f"Unexpected published file length: {path}")
    key = digest if is_derisked_shard(name) else name
    if state["cache"].get(key) != fingerprint:
        if size >= 1 << 30:
            print(f"Verifying published {name} ({size / 1e9:.2f} GB)", file=sys.stderr, flush=True)
        if cached_digest(path.resolve(), tuple(fingerprint), len(digest)) != digest or stamp(path) != fingerprint:
            raise ValueError(f"Published file checksum mismatch or file changed during validation: {path}")
        state["cache"][key] = fingerprint
    return path


def verify_cache(name, expected, state):
    return verify_object(cached_object(name, expected, state), name, expected, state)


def missing_common():
    # Transfer a shared content object once, even if the release names it twice.
    unique = {}
    for name, expected in COMMON.items():
        unique.setdefault(expected, name)
    missing = []
    for expected, name in unique.items():
        blobs = blob_directory(name)
        existing = cached_object(name, expected)
        slot = blobs / (".inkling-" + expected[1] + ".partial")
        if existing is not None and os.path.lexists(slot):
            # The previous writer may have died after publishing the hardlink.
            with locked_blobs(blobs):
                if os.path.lexists(slot):
                    verify_object(existing, name, expected, {"cache": {}})
                    blob = blobs / expected[1]
                    finish_common_links(name, existing, blob)
                    clear_partial(slot, blob)
        if existing is None:
            missing.append(name)
    return missing


def stream_common(name, output):
    expected = COMMON[name]
    src = cached_object(name, expected)
    if src is None or not src.resolve().is_relative_to(hub_cache()) or src.stat().st_size != expected[0]:
        raise ValueError(f"Missing published shared object: {name}")
    # The receiver verifies all bytes against the release pin before publishing.
    with src.open("rb") as fp:
        shutil.copyfileobj(fp, output, CHUNK)


@contextmanager
def locked_blobs(blobs):
    if not blobs.resolve().is_relative_to(hub_cache()):
        raise ValueError("Hub blob directory resolves outside the cache")
    blobs.mkdir(parents=True, exist_ok=True)
    directory = os.open(blobs, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        yield directory
    finally:
        os.close(directory)


def partial_payload(slot, blob):
    s = slot.lstat()
    if not stat.S_ISDIR(s.st_mode) or s.st_uid != os.getuid() or s.st_mode & 0o077:
        raise ValueError(f"Foreign or unsafe shared-object staging directory: {slot}")
    items = list(slot.iterdir())
    if not items:
        return None
    if len(items) != 1:
        raise ValueError(f"Unexpected files in shared-object staging directory: {slot}")
    p = items[0]
    s = p.lstat()
    marker = f"payload-{s.st_ino:x}"
    blank = p.name == "new" and s.st_size == 0 and s.st_nlink == 1
    linked = s.st_nlink == 2 and blob.is_file() and p.samefile(blob)
    if (not stat.S_ISREG(s.st_mode) or s.st_uid != os.getuid() or
            not (blank or p.name == marker) or not (s.st_nlink == 1 or linked)):
        raise ValueError(f"Foreign or unsafe shared-object partial: {p}")
    return p


def clear_partial(slot, blob):
    payload = partial_payload(slot, blob)
    if payload is not None:
        payload.unlink()
    slot.rmdir()


def finish_common_links(name, existing, blob):
    if not blob.is_file():
        return  # cached in another repository
    expected = COMMON[name]
    if existing is not None and not existing.samefile(blob):
        verify_object(blob, name, expected, {"cache": {}})
    root = snapshot(DERISKED_REPO, DERISKED_REVISION) if is_derisked_shard(name) else snapshot()
    for alias, other in COMMON.items():
        if other != expected:
            continue
        target = root / alias
        if not target.parent.resolve().is_relative_to(hub_cache()):
            raise ValueError(f"Snapshot directory resolves outside the cache: {alias}")
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            target.symlink_to(os.path.relpath(blob, target.parent))
        except FileExistsError:
            if not target.is_file() or not target.samefile(blob):
                verify_object(target, alias, expected, {"cache": {}})


def receive_common(name, stream):
    size, digest = COMMON[name]
    blobs = blob_directory(name)
    blob = blobs / digest
    slot = blobs / (".inkling-" + digest + ".partial")
    with locked_blobs(blobs) as directory:
        existing = cached_object(name, COMMON[name])
        if existing is not None:
            verify_object(existing, name, COMMON[name], {"cache": {}})
        if os.path.lexists(slot):
            clear_partial(slot, blob)
        h = object_digest(size, len(digest))
        out = None
        temporary = None
        try:
            if existing is None:
                slot.mkdir(mode=0o700)
                path = slot / "new"
                out = path.open("xb")
                opened = os.fstat(out.fileno())
                temporary = slot / f"payload-{opened.st_ino:x}"
                path.rename(temporary)
                slotfd = os.open(slot, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(slotfd)  # persist the ownership marker before writing large payloads
                finally:
                    os.close(slotfd)
            remaining = size
            while remaining:
                data = stream.read(min(CHUNK, remaining))
                if not data:
                    raise ValueError(f"Incomplete shared object: {name}")
                if out is not None:
                    out.write(data)
                h.update(data)
                remaining -= len(data)
            if stream.read(1) or h.hexdigest() != digest:
                raise ValueError(f"Shared object checksum or extent differs: {name}")
            if out is not None:
                out.flush()
                os.fsync(out.fileno())
            if temporary is not None:
                try:
                    os.link(temporary, blob)
                except FileExistsError:
                    verify_object(blob, name, COMMON[name], {"cache": {}})
                os.fsync(directory)
            finish_common_links(name, existing, blob)
        finally:
            if out is not None:
                out.close()
            if temporary is not None:
                clear_partial(slot, blob)


def align(n):
    return (n + ALIGN - 1) // ALIGN * ALIGN


def layout(count):
    scales = align(HEADER.size + count * META.size)
    words = align(scales + count * 3 * SCALES * 2)
    return scales, words, align(words + count * 3 * WORDS * 4)


@lru_cache(maxsize=1)
def xxh64():
    try:
        fn = ctypes.CDLL(ctypes.util.find_library("xxhash") or "libxxhash.so.0").XXH64
    except OSError as exc:
        raise ValueError("Rank slicing requires the system libxxhash library (Ubuntu: libxxhash0).") from exc
    fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulonglong]
    fn.restype = ctypes.c_ulonglong
    return fn


def hash_section(data, start, length):
    # The pointer addresses a private map of a file opened read-only. XXH64 only reads it.
    pointer = ctypes.addressof(ctypes.c_char.from_buffer(data, start))
    return xxh64()(pointer, length, 0)


def header(data, layer, count, rank=None):
    scales, words, total = layout(count)
    if len(data) != total:
        raise ValueError(f"Wrong TFPW extent for layer {layer}: {len(data)}")
    h = list(HEADER.unpack_from(data))
    if (h[:8] != [0x57504654, 3, layer, count, count * 3, HIDDEN, INTER, 1] or
            h[9:14] != [count * 3 * WORDS, count * 3 * SCALES, HEADER.size, scales, words]):
        raise ValueError(f"Wrong TFPW geometry or sections for layer {layer}")
    if rank is not None and h[18].rstrip(b"\0") != f"tfq3-small-ep4-r{rank}".encode():
        raise ValueError(f"Wrong expert rank in layer {layer}")
    return h


def expert_meta(data, h, first, count):
    start = h[11] + first * META.size
    meta = bytearray(data[start:start + count * META.size])
    for i in range(count):
        original = 3 * (first + i)
        off = i * META.size
        m = META.unpack_from(meta, off)
        if (m[0] != 4 or m[2:5] != tuple((original + j) * WORDS for j in range(3)) or
                m[5:8] != tuple((original + j) * SCALES for j in range(3))):
            raise ValueError(f"Unexpected TFQ4 projection offsets at expert {first + i}")
        if first:
            struct.pack_into("<3Q3I", meta, off + 8, *[n - first * 3 * WORDS for n in m[2:5]],
                             *[n - first * 3 * SCALES for n in m[5:8]])
    return meta


def section_chunks(data, offset, size):
    for i in range(0, size, CHUNK):
        yield data[offset + i:offset + min(i + CHUNK, size)]


def slice_chunks(path, rank, layer, verified=None):
    with path.open("rb") as fp, mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_COPY) as data:
        initial = file_identity(os.fstat(fp.fileno()))
        if verified is not None and initial != verified:
            raise ValueError(f"Published layer {layer} changed after validation")
        h = header(data, layer, EXPERTS)
        first = rank * COUNT
        meta = expert_meta(data, h, first, COUNT)
        so = h[12] + first * 3 * SCALES * 2
        wo = h[13] + first * 3 * WORDS * 4
        ns, nw = COUNT * 3 * SCALES, COUNT * 3 * WORDS
        out_scales, out_words, total = layout(COUNT)
        checks = (hash_section(meta, 0, len(meta)), hash_section(data, so, ns * 2), hash_section(data, wo, nw * 4))
        h[3:5] = [COUNT, COUNT * 3]
        h[8:] = [h[8] // WORLD, nw, ns, HEADER.size, out_scales, out_words, *checks, 0,
                 f"tfq3-small-ep4-r{rank}".encode()]
        yield HEADER.pack(*h)
        yield meta
        yield bytes(out_scales - HEADER.size - len(meta))
        yield from section_chunks(data, so, ns * 2)
        yield bytes(out_words - out_scales - ns * 2)
        # Keep at least one payload byte until we know the verified inode was stable
        # throughout the transfer. On a cache race the receiver sees a short stream.
        yield from section_chunks(data, wo, nw * 4 - 1)
        tail = data[wo + nw * 4 - 1:wo + nw * 4] + bytes(total - out_words - nw * 4)
        if file_identity(os.fstat(fp.fileno())) != initial:
            raise ValueError(f"Published layer {layer} changed while reading")
        yield tail


def slice_digest(path, rank, layer, verified=None):
    digest = hashlib.sha256()
    for block in slice_chunks(path, rank, layer, verified):
        digest.update(block)
    return digest.hexdigest()


def verify_slice(path, rank, layer):
    with path.open("rb") as fp, mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_COPY) as data:
        h = header(data, layer, COUNT, rank)
        expert_meta(data, h, 0, COUNT)
        checks = [hash_section(data, h[11], COUNT * META.size),
                  hash_section(data, h[12], h[10] * 2), hash_section(data, h[13], h[9] * 4)]
        if checks != h[14:17]:
            raise ValueError(f"Corrupt expert section at rank {rank}, layer {layer}")


@contextmanager
def lock_view(create=False):
    if create:
        VIEW.mkdir(exist_ok=True)
    if VIEW.is_symlink() or not VIEW.is_dir():
        raise ValueError(f"Expected a rank-local view directory: {VIEW}")
    fd = os.open(VIEW, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def write_json(path, value):
    tmp = path.with_suffix(".json.tmp")
    tmp.unlink(missing_ok=True)
    try:
        with tmp.open("x") as out:
            json.dump(value, out, sort_keys=True)
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_state(rank, initialize=False):
    path = VIEW / ".prepare.json"
    if not path.is_file():
        # The first atomic marker write may have lost power before rename.
        if not initialize or set(VIEW.iterdir()) - {VIEW / ".prepare.json.tmp"}:
            raise ValueError(f"Run init in a fresh recipe view; cannot adopt an unregistered view at {VIEW}")
        state = {"repo": REPO, "revision": REVISION, "rank": rank, "cache": {}, "slices": {}}
        write_json(path, state)
        return state
    state = json.loads(path.read_text())
    if (state["repo"], state["revision"], state["rank"]) != (REPO, REVISION, rank):
        raise ValueError("Existing view belongs to a different revision or rank")
    return state


def replace_with_reference(path, src):
    tmp = path.with_name(path.name + ".link.tmp")
    tmp.unlink(missing_ok=True)
    try:
        tmp.symlink_to(src)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def reference(name, src, create, view=None):
    view = VIEW if view is None else view
    path = view / name
    if not path.parent.resolve().is_relative_to(view):
        raise ValueError(f"Rank view directory resolves elsewhere: {path.parent}")
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not os.path.lexists(path):
            path.symlink_to(src)
        elif path.is_symlink() and not path.exists() and path.resolve().is_relative_to(hub_cache()):
            # Restore a formerly valid cache reference after the Hub snapshot was pruned.
            replace_with_reference(path, src)
    if not path.is_symlink() or path.resolve(strict=True) != src.resolve(strict=True):
        raise ValueError(f"Unexpected cache reference: {path}")


def common_files(state, create):
    view = model_view()
    if create:
        view.mkdir(exist_ok=True)
    if view.is_symlink() or not view.is_dir():
        raise ValueError(f"Expected a rank-local model directory: {view}")
    for name, expected in COMMON.items():
        reference(name, verify_cache(name, expected, state), create, view)
    index = json.loads((view / "dense-source/model.safetensors.index.json").read_text())["weight_map"]
    if set(index.values()) != {Path(n).name for n in COMMON if n.startswith("dense-source/") and n.endswith(".safetensors")}:
        raise ValueError("Dense index points outside the four published weight shards")
    if view != VIEW:
        # Experts and the rank descriptor live in exactly one place. A fresh
        # worker receives its slices after init, so links may initially dangle.
        for name in (*LAYERS, "rank.json"):
            path = view / name
            target = VIEW / name
            if create and not os.path.lexists(path):
                path.symlink_to(target)
            if not path.is_symlink() or path.readlink() != target:
                raise ValueError(f"Unexpected shared rank reference: {path}")


def missing_layers(rank, state):
    missing = []
    for layer, (name, expected) in enumerate(LAYERS.items()):
        dest = VIEW / name
        if dest.is_symlink():
            reference(name, verify_cache(name, expected, state), False)
        elif dest.is_file():
            fingerprint = stamp(dest)
            receipt = state["slices"].get(name)
            # Only an authenticated source stream or a source-derived SHA can bind a
            # slice to the release. Its embedded XXH checks alone cannot establish that.
            if not receipt:
                missing.append(layer)
            elif receipt["stat"] != fingerprint:
                if file_digest(dest, hashlib.sha256()) == receipt["sha256"] and stamp(dest) == fingerprint:
                    receipt["stat"] = fingerprint
                else:
                    missing.append(layer)
        elif os.path.lexists(dest):
            raise ValueError(f"Unexpected rank file type: {dest}")
        else:
            missing.append(layer)
    return missing


def receive(rank, layer, stream, state):
    name = f"layer_{layer:02d}.tffpw"
    dest = VIEW / name
    if dest.is_symlink() or (dest.exists() and not dest.is_file()):
        raise ValueError(f"Cannot replace a cache reference or special file: {dest}")
    if dest.is_file():
        fingerprint = stamp(dest)
        receipt = state["slices"].get(name)
        if receipt and receipt["stat"] == fingerprint:
            # A concurrent or retried sender can arrive after a successful transfer.
            # Consume its stream without staging a second copy of the validated slice.
            with dest.open("rb") as existing:
                while block := existing.read(CHUNK):
                    if stream.read(len(block)) != block:
                        raise ValueError(f"Retransmission differs from the valid rank layer: {name}")
            if stream.read(1):
                raise ValueError(f"Trailing data in layer {layer} transfer")
            return
    # The rank lock reserves this deterministic partial. Interrupted runs reuse the space.
    tmp = VIEW / (name + ".partial")
    tmp.unlink(missing_ok=True)
    try:
        digest = hashlib.sha256()
        with tmp.open("xb") as fp:
            remaining = layout(COUNT)[2]
            while remaining:
                block = stream.read(min(remaining, CHUNK))
                if not block:
                    raise ValueError(f"Incomplete stream for layer {layer}; rerun setup to resume")
                fp.write(block)
                digest.update(block)
                remaining -= len(block)
            if stream.read(1):
                raise ValueError(f"Trailing data in layer {layer} transfer")
            fp.flush()
            os.fsync(fp.fileno())
        verify_slice(tmp, rank, layer)
        os.replace(tmp, dest)
        state["slices"][name] = {"stat": stamp(dest), "sha256": digest.hexdigest()}
    finally:
        tmp.unlink(missing_ok=True)


def adopt(rank, layer, src, expected, state):
    name = f"layer_{layer:02d}.tffpw"
    dest = VIEW / name
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError("Expected a SHA-256 from slice-id on the verified source")
    if not src.is_file() or src.is_symlink() or src.stat().st_size != layout(COUNT)[2]:
        raise ValueError(f"Expected a regular rank slice at {src}")
    initial = stamp(src)
    verify_slice(src, rank, layer)
    if file_digest(src, hashlib.sha256()) != expected or stamp(src) != initial:
        raise ValueError(f"Existing slice differs from the published source derivative: {src}")
    if os.path.lexists(dest):
        if dest.is_symlink() or not os.path.samefile(src, dest):
            raise ValueError(f"Cannot adopt over an existing different file: {dest}")
    else:
        os.link(src, dest)
    state["slices"][name] = {"stat": stamp(dest), "sha256": expected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("normal", "derisked"), default="normal")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("cache-path", help="print the absolute Hub directory to mount inside Docker")
    sub.add_parser("cached-layers", help="count full published layers available locally by file size")
    sub.add_parser("missing-common", help="list uncached shared objects for wired staging")
    for cmd in ("stream-common", "receive-common"):
        sub.add_parser(cmd).add_argument("name", choices=COMMON)
    for cmd in ("init", "missing", "stream", "receive", "check", "slice-id", "adopt"):
        p = sub.add_parser(cmd)
        p.add_argument("rank", type=int, choices=range(WORLD))
        if cmd == "init":
            p.add_argument("--source", action="store_true", help="fetch all full layers into this node's Hub cache")
            p.add_argument("--offline", action="store_true")
        if cmd in {"stream", "receive", "slice-id", "adopt"}:
            p.add_argument("layer", type=int, choices=range(len(LAYERS)))
        if cmd == "adopt":
            p.add_argument("file", type=Path)
            p.add_argument("sha256", help="expected slice-id computed on the verified source")
    args = parser.parse_args()
    select_model(args.model)
    if args.action == "cache-path":
        print(hub_cache())
        return
    if args.action == "missing-common":
        print(json.dumps(missing_common()))
        return
    if args.action == "stream-common":
        stream_common(args.name, sys.stdout.buffer)
        return
    if args.action == "receive-common":
        receive_common(args.name, sys.stdin.buffer)
        return
    if args.action == "cached-layers":
        count = 0
        for name, expected in LAYERS.items():
            cached = cached_object(name, expected)
            if cached is not None and cached.stat().st_size == expected[0]:
                count += 1
        print(count)
        return
    if args.action in {"stream", "slice-id"}:
        # rank here is the *destination*. Multiple destinations may stream from the same source.
        name = f"layer_{args.layer:02d}.tffpw"
        state = json.loads((VIEW / ".prepare.json").read_text())
        state = read_state(state["rank"])
        src = verify_cache(name, LAYERS[name], state)
        if args.action == "slice-id":
            print(slice_digest(src, args.rank, args.layer, state["cache"][name]))
        else:
            for block in slice_chunks(src, args.rank, args.layer, state["cache"][name]):
                sys.stdout.buffer.write(block)
            sys.stdout.buffer.flush()
        return
    with lock_view(create=args.action == "init"):
        state = read_state(args.rank, initialize=args.action == "init")
        before = json.dumps(state, sort_keys=True)
        rank_path = VIEW / "rank.json"
        rank_info = {"rank": args.rank, "world": WORLD}
        if args.action == "init":
            xxh64()
            fetch_missing({**COMMON, **LAYERS} if args.source else COMMON, args.offline, state)
            common_files(state, True)
            if not rank_path.exists():
                write_json(rank_path, rank_info)
            for layer, (name, expected) in enumerate(LAYERS.items()):
                if cached_object(name, expected) is not None:
                    src = verify_cache(name, expected, state)
                    dest = VIEW / name
                    if dest.is_file() and not dest.is_symlink():
                        if name not in state["slices"]:
                            # A crash can leave a complete slice before its receipt was committed.
                            if file_digest(dest, hashlib.sha256()) != slice_digest(src, args.rank, layer, state["cache"][name]):
                                raise ValueError(f"Unregistered file differs from the published rank layer: {dest}")
                        # This recipe-owned derivative is redundant now that the full, verified
                        # layer is local. Rebinding also repairs a damaged former worker slice.
                        replace_with_reference(dest, src)
                        state["slices"].pop(name, None)
                    reference(name, src, True)
                elif args.source:
                    raise ValueError(f"Source needs the verified full published layer at {snapshot() / name}")
        if rank_path.is_symlink() or json.loads(rank_path.read_text()) != rank_info:
            raise ValueError(f"Unexpected rank descriptor: {rank_path}")
        if args.action == "receive":
            receive(args.rank, args.layer, sys.stdin.buffer, state)
        elif args.action == "adopt":
            adopt(args.rank, args.layer, args.file, args.sha256, state)
        elif args.action in {"missing", "check"}:
            common_files(state, False)
            missing = missing_layers(args.rank, state)
            if args.action == "missing":
                print(*missing)
            elif missing:
                raise ValueError(f"Rank {args.rank} has missing or damaged layers: {missing}")
        if json.dumps(state, sort_keys=True) != before:
            write_json(VIEW / ".prepare.json", state)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(f"prepare: {error}")
