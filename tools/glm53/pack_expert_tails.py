#!/usr/bin/env python3
"""Pack the tail of every streamed GLM-5.3 Flash expert into one file for a second drive.

With --stream-experts, a missing expert's gate, up and down projections are
read from the model's drive. When MODEL.gguf.expert-tails exists beside the
first shard (the file itself or a symlink to it on another NVMe drive), each
projection's read is split: the head comes from the GGUF and the tail from
this file at the same time, so the two drives' bandwidths add. The bytes are
copied unchanged, so results do not change.

    uv run -q --no-project --with gguf --with numpy python -I \\
        tools/glm53/pack_expert_tails.py --model MODEL-00001-of-0000N.gguf \\
        --out /second-drive/MODEL.expert-tails
    ln -s /second-drive/MODEL.expert-tails MODEL-00001-of-0000N.gguf.expert-tails

The layout is Gufo's expert-store tails format (the one ds41 packs). Store
layer L is blk.(L + 3): the streamed trunk blocks 3 to 44; the MTP block's
experts stay resident unless --mtp packs them. For each projection the file
keeps the bytes from a cut point (--head, the smallest share read from the
GGUF, rounded up to 4 KiB) to its end. An expert's three tails are adjacent, each padded to
4 KiB, so direct I/O reads one record. On btrfs the file is created without
copy-on-write (which also disables compression), as direct I/O needs.

Header (8 KiB, little endian): magic "GUFOETL1", u32 version, u32 layers,
u32 experts, u32 head share in millionths, u32 shards, u64 size per shard;
per layer and projection: u64 expert bytes, u64 cut, u64 padded tail,
u64 offset of expert 0 in its shard, u32 shard index; per layer: u64 first
record offset, u64 record bytes.
"""
import argparse
import fcntl
import hashlib
import mmap
import os
import re
import struct
from pathlib import Path

from gguf import GGUFReader

FIRST_STREAMED = 3  # blk.0-2 are dense
TRUNK_LAYERS = 42  # blk.3-44
ALL_LAYERS = 43  # blk.3-45 (includes blk.45 MTP)
ALIGN = 4096
HEADER = 8192
MAGIC = b"GUFOETL1"
VERSION = 1
FS_IOC_GETFLAGS = 0x80086601
FS_IOC_SETFLAGS = 0x40086602
FS_NOCOW_FL = 0x00800000
PROJ = ("gate", "up", "down")


def shards(first: Path) -> list[Path]:
    match = re.fullmatch(r"(.*)-00001-of-(\d{5})\.gguf", str(first))
    if not match:
        return [first]
    return [Path(f"{match[1]}-{i:05d}-of-{match[2]}.gguf") for i in range(1, int(match[2]) + 1)]


def expert_spans(paths: list[Path], n_layer: int):
    """{layer: [(shard, offset of expert 0, expert bytes)] for gate, up, down}, and the expert count."""
    spans, counts = {}, set()
    for index, path in enumerate(paths):
        for t in GGUFReader(path).tensors:
            match = re.fullmatch(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight", t.name)
            if not match:
                continue
            layer = int(match[1]) - FIRST_STREAMED
            if not 0 <= layer < n_layer:
                continue
            experts = int(t.shape[-1])
            counts.add(experts)
            if t.n_bytes % experts:
                raise SystemExit(f"{t.name}: {t.n_bytes} bytes over {experts} experts")
            spans.setdefault(layer, [None] * 3)[PROJ.index(match[2])] = (
                index, int(t.data_offset), int(t.n_bytes) // experts)
    if sorted(spans) != list(range(n_layer)) or any(None in v for v in spans.values()):
        raise SystemExit(f"expected gate, up and down experts in blk.{FIRST_STREAMED}-"
                         f"{FIRST_STREAMED + n_layer - 1}")
    if len(counts) != 1:
        raise SystemExit("every expert tensor needs the same expert count")
    return spans, counts.pop()


def pad(n: int) -> int:
    return (n + ALIGN - 1) // ALIGN * ALIGN


def set_nocow(fd: int) -> bool:
    """Marks an empty file NOCOW where supported (btrfs); False if not set."""
    try:
        flags = struct.unpack("l", fcntl.ioctl(fd, FS_IOC_GETFLAGS, struct.pack("l", 0)))[0]
        fcntl.ioctl(fd, FS_IOC_SETFLAGS, struct.pack("l", flags | FS_NOCOW_FL))
        flags = struct.unpack("l", fcntl.ioctl(fd, FS_IOC_GETFLAGS, struct.pack("l", 0)))[0]
        return bool(flags & FS_NOCOW_FL)
    except OSError:
        return False


def read_direct(fd: int, buf: mmap.mmap, offset: int, size: int) -> memoryview:
    start = offset // ALIGN * ALIGN
    length = pad(offset - start + size)
    view = memoryview(buf)[:length]
    done = 0
    while done < offset - start + size:
        got = os.preadv(fd, [view[done:]], start + done)
        if not got:
            raise OSError("short read")
        done += got
    return view[offset - start:offset - start + size]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="first GGUF shard")
    parser.add_argument("--out", type=Path, required=True,
                        help="output file on the second drive; link it as MODEL.gguf.expert-tails")
    parser.add_argument("--head", type=float, default=0.5,
                        help="smallest share of each projection read from the GGUF (default 0.5)")
    parser.add_argument("--mtp", action="store_true",
                        help="also pack blk.45 (43 layers), which then streams; by default "
                             "its experts stay resident, as drafting runs them every step (E51)")
    parser.add_argument("--no-mtp", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 0.0 < args.head < 1.0:
        parser.error("--head must be between 0 and 1")
    n_layer = ALL_LAYERS if args.mtp and not args.no_mtp else TRUNK_LAYERS
    paths = shards(args.model)
    spans, n_expert = expert_spans(paths, n_layer)

    table, first_record, record_bytes = {}, {}, {}
    offset = HEADER
    for layer in range(n_layer):
        record = 0
        for p, (shard, base, size) in enumerate(spans[layer]):
            # A page-aligned cut lets the tail's direct read land in place in
            # the expert's page-aligned cache slot.
            cut = -(-int(size * args.head) // ALIGN) * ALIGN
            if not 0 < cut < size:
                raise SystemExit(f"layer {layer} projection {p}: {size} bytes cannot be cut at {args.head}")
            table[layer, p] = (size, cut, pad(size - cut), base, shard)
            record += pad(size - cut)
        first_record[layer], record_bytes[layer] = offset, record
        offset += record * n_expert
    total = offset

    header = bytearray(HEADER)
    struct.pack_into("<8sIIIII", header, 0, MAGIC, VERSION, n_layer, n_expert,
                     round(args.head * 1e6), len(paths))
    pos = 28
    for path in paths:
        struct.pack_into("<Q", header, pos, path.stat().st_size)
        pos += 8
    for layer in range(n_layer):
        for p in range(3):
            struct.pack_into("<QQQQI", header, pos, *table[layer, p])
            pos += 36
    for layer in range(n_layer):
        struct.pack_into("<QQ", header, pos, first_record[layer], record_bytes[layer])
        pos += 16
    if pos > HEADER:
        raise SystemExit("header overflow")

    print(f"{n_layer} layers x {n_expert} experts, head share {args.head:.2f}: "
          f"{total / 2**30:.2f} GiB to {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + ".partial")
    tmp.unlink(missing_ok=True)
    out = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    if not set_nocow(out):
        print("note: could not mark the file NOCOW (fine on ext4/xfs; on btrfs direct reads would be buffered)")
    src = [os.open(p, os.O_RDONLY | os.O_DIRECT) for p in paths]
    buf = mmap.mmap(-1, 64 << 20)
    digest = hashlib.sha256()
    try:
        os.ftruncate(out, total)
        os.pwrite(out, bytes(header), 0)
        done = 0
        for layer in range(n_layer):
            for p in range(3):
                size, cut, _, base, shard = table[layer, p]
                piece = sum(table[layer, q][2] for q in range(p))
                for e in range(n_expert):
                    data = read_direct(src[shard], buf, base + e * size + cut, size - cut)
                    os.pwrite(out, data, first_record[layer] + e * record_bytes[layer] + piece)
                    if e in (0, n_expert - 1):
                        digest.update(data)
                    data.release()
                    done += size - cut
            print(f"\r  blk.{layer + FIRST_STREAMED:2d}: {done / 2**30:6.1f} GiB", end="", flush=True)
        os.fsync(out)
    finally:
        buf.close()
        for fd in src:
            os.close(fd)
        os.close(out)
    os.replace(tmp, args.out)
    print(f"\ndone; sample digest {digest.hexdigest()[:16]}")
    print(f"to use it: ln -s {args.out.resolve()} {args.model}.expert-tails")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
