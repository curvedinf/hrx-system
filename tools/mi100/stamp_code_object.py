# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Stamp a required workgroup size into an AMDGPU code object.

A dispatch through a Loom command program carries workgroup counts and no
workgroup size; the HAL driver takes the size from the kernel's
``.reqd_workgroup_size`` metadata and otherwise launches one lane per
workgroup. A kernel compiled outside Loom declares no such size unless its
source language can: OpenCL C can, HIP C++, Triton and FlyDSL kernels cannot,
and the int8-aiter kernels for gfx908 carry only a maximum size. A
``kernel.extern`` declares the size in its configuration region, and this
tool writes that declaration into the code object at packaging, so the driver
enforces the contract on every dispatch.

The tool rewrites the AMDGPU metadata note of a little-endian ELF64 code
object. The HAL driver reads the note through the program headers, so both
the note segment and the note section move to the rewritten table and the
old bytes are cleared. It needs nothing but the standard library.
"""

import argparse
import json
import struct
import sys
from pathlib import Path

# The note clang emits for a code object: owner "AMDGPU", type 32. The older
# HSA metadata note, owner "AMD" and type 30, is not read.
NT_AMDGPU_METADATA = 32
AMDGPU_NOTE_NAME = b"AMDGPU"
SHT_NOTE = 7
PT_NOTE = 4
ELF_HEADER_SIZE = 64
NOTE_ALIGNMENT = 4


class StampError(Exception):
    """A code object or request the tool refuses."""


# ---------------------------------------------------------------------------
# MessagePack
# ---------------------------------------------------------------------------


def _read(data, offset, count):
    end = offset + count
    if end > len(data):
        raise StampError("metadata ends inside a value")
    return data[offset:end], end


def _read_uint(data, offset, count):
    chunk, end = _read(data, offset, count)
    return int.from_bytes(chunk, "big"), end


def msgpack_decode(data, offset=0):
    """Decodes one MessagePack value, returning it and the next offset."""
    tag, offset = _read_uint(data, offset, 1)
    if tag <= 0x7F:
        return tag, offset
    if tag >= 0xE0:
        return tag - 0x100, offset
    if (tag & 0xE0) == 0xA0:  # fixstr
        text, offset = _read(data, offset, tag & 0x1F)
        return text.decode("utf-8"), offset
    if (tag & 0xF0) == 0x80:  # fixmap
        return _decode_map(data, offset, tag & 0x0F)
    if (tag & 0xF0) == 0x90:  # fixarray
        return _decode_array(data, offset, tag & 0x0F)
    if tag in (0xC4, 0xC5, 0xC6):  # bin8, bin16, bin32
        length, offset = _read_uint(data, offset, 1 << (tag - 0xC4))
        chunk, offset = _read(data, offset, length)
        return chunk, offset
    if tag == 0xCA:  # float32
        chunk, offset = _read(data, offset, 4)
        return struct.unpack(">f", chunk)[0], offset
    if tag == 0xCB:  # float64
        chunk, offset = _read(data, offset, 8)
        return struct.unpack(">d", chunk)[0], offset
    if tag == 0xCC:
        return _read_uint(data, offset, 1)
    if tag == 0xCD:
        return _read_uint(data, offset, 2)
    if tag == 0xCE:
        return _read_uint(data, offset, 4)
    if tag == 0xCF:
        return _read_uint(data, offset, 8)
    if tag == 0xD0:
        value, end = _read_uint(data, offset, 1)
        return (value - 0x100 if value & 0x80 else value), end
    if tag == 0xD1:
        value, end = _read_uint(data, offset, 2)
        return (value - 0x10000 if value & 0x8000 else value), end
    if tag == 0xD2:
        value, end = _read_uint(data, offset, 4)
        return (value - 0x100000000 if value & 0x80000000 else value), end
    if tag == 0xD3:
        value, end = _read_uint(data, offset, 8)
        return (
            value - 0x10000000000000000 if value & 0x8000000000000000 else value,
        ), end
    if tag == 0xD9:  # str8
        length, offset = _read_uint(data, offset, 1)
        text, offset = _read(data, offset, length)
        return text.decode("utf-8"), offset
    if tag == 0xDA:  # str16
        length, offset = _read_uint(data, offset, 2)
        text, offset = _read(data, offset, length)
        return text.decode("utf-8"), offset
    if tag == 0xDB:  # str32
        length, offset = _read_uint(data, offset, 4)
        text, offset = _read(data, offset, length)
        return text.decode("utf-8"), offset
    if tag == 0xDC:
        count, offset = _read_uint(data, offset, 2)
        return _decode_array(data, offset, count)
    if tag == 0xDD:
        count, offset = _read_uint(data, offset, 4)
        return _decode_array(data, offset, count)
    if tag == 0xDE:
        count, offset = _read_uint(data, offset, 2)
        return _decode_map(data, offset, count)
    if tag == 0xDF:
        count, offset = _read_uint(data, offset, 4)
        return _decode_map(data, offset, count)
    if tag == 0xC0:
        return None, offset
    if tag in (0xC2, 0xC3):
        return tag == 0xC3, offset
    raise StampError(f"unsupported metadata tag 0x{tag:02X}")


def _decode_array(data, offset, count):
    values = []
    for _ in range(count):
        value, offset = msgpack_decode(data, offset)
        values.append(value)
    return values, offset


def _decode_map(data, offset, count):
    values = {}
    for _ in range(count):
        key, offset = msgpack_decode(data, offset)
        value, offset = msgpack_decode(data, offset)
        values[key] = value
    return values, offset


def _encode_uint(value, width):
    return value.to_bytes(width, "big")


def msgpack_encode(value):
    """Encodes a value with the encodings the HAL driver's reader admits."""
    if value is None:
        return b"\xc0"
    if value is True:
        return b"\xc3"
    if value is False:
        return b"\xc2"
    if isinstance(value, int):
        if 0 <= value <= 0x7F:
            return bytes([value])
        if value > 0:
            for tag, width in ((0xCC, 1), (0xCD, 2), (0xCE, 4), (0xCF, 8)):
                if value < 1 << (8 * width):
                    return bytes([tag]) + _encode_uint(value, width)
        else:
            signed = (
                (0xD0, 1, 0x80),
                (0xD1, 2, 0x8000),
                (0xD2, 4, 0x80000000),
                (0xD3, 8, 0x8000000000000000),
            )
            for tag, width, limit in signed:
                if -limit <= value < 0:
                    return bytes([tag]) + _encode_uint(value + 2 * limit, width)
        raise StampError(f"integer {value} is out of range")
    if isinstance(value, float):
        chunk = struct.pack(">d", value)
        return b"\xcb" + chunk
    if isinstance(value, str):
        data = value.encode("utf-8")
        if len(data) <= 31:
            return bytes([0xA0 | len(data)]) + data
        for tag, width in ((0xD9, 1), (0xDA, 2), (0xDB, 4)):
            if len(data) < 1 << (8 * width):
                return bytes([tag]) + _encode_uint(len(data), width) + data
        raise StampError("string is too long")
    if isinstance(value, bytes):
        for tag, width in ((0xC4, 1), (0xC5, 2), (0xC6, 4)):
            if len(value) < 1 << (8 * width):
                return bytes([tag]) + _encode_uint(len(value), width) + value
        raise StampError("bytes are too long")
    if isinstance(value, (list, tuple)):
        if len(value) <= 15:
            head = bytes([0x90 | len(value)])
        elif len(value) < 1 << 16:
            head = b"\xdc" + _encode_uint(len(value), 2)
        else:
            head = b"\xdd" + _encode_uint(len(value), 4)
        return head + b"".join(msgpack_encode(item) for item in value)
    if isinstance(value, dict):
        if len(value) <= 15:
            head = bytes([0x80 | len(value)])
        elif len(value) < 1 << 16:
            head = b"\xde" + _encode_uint(len(value), 2)
        else:
            head = b"\xdf" + _encode_uint(len(value), 4)
        return head + b"".join(
            msgpack_encode(key) + msgpack_encode(item) for key, item in value.items()
        )
    raise StampError(f"unsupported metadata value of {type(value).__name__}")


# ---------------------------------------------------------------------------
# ELF notes
# ---------------------------------------------------------------------------


def _pad(length):
    return (-length) % NOTE_ALIGNMENT


def notes_decode(section):
    """Splits a note section into (name, type, description) records."""
    records = []
    offset = 0
    while offset < len(section):
        if offset + 12 > len(section):
            raise StampError("note header is truncated")
        name_size, desc_size, kind = struct.unpack_from("<III", section, offset)
        offset += 12
        name_end = offset + name_size
        desc_offset = name_end + _pad(name_size)
        desc_end = desc_offset + desc_size
        if desc_end > len(section):
            raise StampError("note is truncated")
        records.append((section[offset:name_end], kind, section[desc_offset:desc_end]))
        offset = desc_end + _pad(desc_size)
    return records


def notes_encode(records):
    blob = bytearray()
    for name, kind, desc in records:
        blob += struct.pack("<III", len(name), len(desc), kind)
        blob += name + bytes(_pad(len(name)))
        blob += desc + bytes(_pad(len(desc)))
    return bytes(blob)


def _parse_note(section, name=AMDGPU_NOTE_NAME, kind=NT_AMDGPU_METADATA):
    # An ELF note name counts its terminating NUL.
    matches = [
        desc
        for note_name, note_type, desc in notes_decode(section)
        if note_name.rstrip(b"\x00") == name and note_type == kind
    ]
    if len(matches) != 1:
        raise StampError(f"expected one AMDGPU metadata note, found {len(matches)}")
    metadata, end = msgpack_decode(matches[0])
    if end != len(matches[0]):
        raise StampError("metadata note has trailing bytes")
    return metadata


# ---------------------------------------------------------------------------
# ELF64
# ---------------------------------------------------------------------------


def _section_headers(image):
    if image[:4] != b"\x7fELF":
        raise StampError("not an ELF image")
    if image[4] != 2 or image[5] != 1:
        raise StampError("expected a little-endian ELF64 image")
    (sh_offset,) = struct.unpack_from("<Q", image, 0x28)
    sh_entry_size, sh_count = struct.unpack_from("<HH", image, 0x3A)
    if sh_entry_size < 40 or sh_offset + sh_entry_size * sh_count > len(image):
        raise StampError("section header table is out of range")
    return sh_offset, sh_entry_size, sh_count


def _note_section(image):
    """Returns (header offset, section offset, section size) of the note table."""
    sh_offset, sh_entry_size, sh_count = _section_headers(image)
    notes = []
    for index in range(sh_count):
        header = sh_offset + index * sh_entry_size
        _, kind, _, _, offset, size = struct.unpack_from("<IIQQQQ", image, header)
        if kind == SHT_NOTE:
            notes.append((header, offset, size))
    if len(notes) != 1:
        raise StampError(f"expected one note section, found {len(notes)}")
    if notes[0][1] + notes[0][2] > len(image):
        raise StampError("note section is out of range")
    return notes[0]


def _note_program_headers(image):
    """Returns (header offset, offset, size) of every PT_NOTE segment."""
    if image[:4] != b"\x7fELF" or image[4] != 2 or image[5] != 1:
        raise StampError("not a little-endian ELF64 image")
    (ph_offset,) = struct.unpack_from("<Q", image, 0x20)
    ph_entry_size, ph_count = struct.unpack_from("<HH", image, 0x36)
    if ph_offset + ph_entry_size * ph_count > len(image):
        raise StampError("program header table is out of range")
    segments = []
    for index in range(ph_count):
        header = ph_offset + index * ph_entry_size
        kind, _, offset, address, physical, size, _, _ = struct.unpack_from(
            "<IIQQQQQQ", image, header
        )
        if kind == PT_NOTE:
            segments.append((header, offset, address, physical, size))
    return segments


def stamp(image, kernel, workgroup_size):
    """Writes ``workgroup_size`` as the required size of ``kernel``.

    Returns (image, report). A kernel that already declares the same size is
    left as it is; a different declared size is refused.
    """
    if len(workgroup_size) != 3 or any(
        not isinstance(dimension, int) or dimension <= 0 for dimension in workgroup_size
    ):
        raise StampError("workgroup size must be three positive dimensions")
    header_offset, section_offset, section_size = _note_section(image)
    section = image[section_offset : section_offset + section_size]
    metadata = _parse_note(section)
    kernels = metadata.get("amdhsa.kernels")
    if not isinstance(kernels, list):
        raise StampError("metadata lists no kernels")
    selected = [
        entry for entry in kernels if kernel is None or entry.get(".name") == kernel
    ]
    if not selected:
        names = ", ".join(str(entry.get(".name")) for entry in kernels)
        raise StampError(f"no kernel named {kernel!r} among: {names}")
    report = {"kernels": []}
    changed = False
    for entry in selected:
        name = entry.get(".name")
        declared = entry.get(".reqd_workgroup_size")
        if declared is not None:
            if list(declared) != list(workgroup_size):
                raise StampError(
                    f"kernel {name!r} declares required workgroup size "
                    f"{list(declared)}, not {list(workgroup_size)}"
                )
            report["kernels"].append({"name": name, "state": "present"})
            continue
        entry[".reqd_workgroup_size"] = list(workgroup_size)
        report["kernels"].append({"name": name, "state": "stamped"})
        changed = True
    if not changed:
        return image, report
    records = notes_decode(section)
    rewritten = []
    for note_name, kind, desc in records:
        if note_name.rstrip(b"\x00") == AMDGPU_NOTE_NAME and kind == NT_AMDGPU_METADATA:
            desc = msgpack_encode(metadata)
        rewritten.append((note_name, kind, desc))
    blob = notes_encode(rewritten)
    # The new note table is appended after the image, aligned as the old one
    # was. The note segment and the note section move to it and the old bytes
    # are cleared, so no reader meets the metadata that was replaced; every
    # other offset stands.
    padding = -len(image) % NOTE_ALIGNMENT
    output = bytearray(image) + bytes(padding) + blob
    new_offset = len(image) + padding
    struct.pack_into("<QQ", output, header_offset + 24, new_offset, len(blob))
    for header, offset, address, physical, _ in _note_program_headers(image):
        # An address that mirrored the file offset keeps mirroring it.
        struct.pack_into(
            "<QQQ",
            output,
            header + 8,
            new_offset,
            new_offset if address == offset else address,
            new_offset if physical == offset else physical,
        )
        struct.pack_into("<QQ", output, header + 32, len(blob), len(blob))
    output[section_offset : section_offset + section_size] = bytes(section_size)
    return bytes(output), report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", type=Path, help="code object to stamp")
    parser.add_argument("output", type=Path, help="stamped code object")
    parser.add_argument(
        "--kernel",
        help="kernel symbol to stamp; every kernel when omitted",
    )
    parser.add_argument(
        "--workgroup-size",
        required=True,
        metavar="X,Y,Z",
        help="required workgroup size the kernel.extern declares",
    )
    args = parser.parse_args(argv)
    try:
        dimensions = tuple(int(part, 0) for part in args.workgroup_size.split(","))
        output, report = stamp(args.source.read_bytes(), args.kernel, dimensions)
    except (StampError, ValueError, OSError) as error:
        print(f"stamp-code-object: {error}", file=sys.stderr)
        return 1
    args.output.write_bytes(output)
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
