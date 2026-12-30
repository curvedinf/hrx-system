# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Tests for stamping a required workgroup size into a code object."""

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools.mi100 import stamp_code_object as stamp

EM_AMDGPU = 0xE0
ELF_HEADER_SIZE = 64
PROGRAM_HEADER_SIZE = 56
SECTION_HEADER_SIZE = 64


def kernel(name, **fields):
    entry = {".name": name, ".symbol": name}
    entry.update(fields)
    return entry


def code_object(kernels, extra_notes=(), note_address=None):
    """Builds a little-endian ELF64 image holding an AMDGPU metadata note.

    Like a code object clang links, it names its note through a PT_NOTE
    program header as well as a note section. |note_address| overrides the
    segment's virtual address, which otherwise mirrors its file offset.
    """
    metadata = {"amdhsa.version": [1, 2], "amdhsa.kernels": kernels}
    # ELF note names count their terminating NUL.
    note = (b"AMDGPU\x00", stamp.NT_AMDGPU_METADATA, stamp.msgpack_encode(metadata))
    text = bytes(range(16))
    notes = stamp.notes_encode([*extra_notes, note])
    program_offset = ELF_HEADER_SIZE
    notes_offset = program_offset + PROGRAM_HEADER_SIZE
    text_offset = notes_offset + len(notes)
    sh_offset = text_offset + len(text)
    header = bytearray(ELF_HEADER_SIZE)
    header[:7] = b"\x7fELF\x02\x01\x01"
    struct.pack_into("<HHI", header, 16, 2, EM_AMDGPU, 1)
    struct.pack_into("<QQ", header, 0x20, program_offset, sh_offset)
    struct.pack_into(
        "<HHHHHH",
        header,
        0x34,
        ELF_HEADER_SIZE,
        PROGRAM_HEADER_SIZE,
        1,
        SECTION_HEADER_SIZE,
        3,
        0,
    )
    address = notes_offset if note_address is None else note_address
    program = struct.pack(
        "<IIQQQQQQ",
        stamp.PT_NOTE,
        4,
        notes_offset,
        address,
        address,
        len(notes),
        len(notes),
        4,
    )
    entries = bytearray()
    entries += bytes(SECTION_HEADER_SIZE)
    for kind, offset, size in (
        (stamp.SHT_NOTE, notes_offset, len(notes)),
        (1, text_offset, len(text)),
    ):
        entries += struct.pack("<IIQQQQIIQQ", 0, kind, 2, 0, offset, size, 0, 0, 4, 0)
    return bytes(header) + program + notes + text + bytes(entries)


def metadata_of(image):
    _, offset, size = stamp._note_section(image)
    return stamp._parse_note(image[offset : offset + size])


class StampCodeObjectTest(unittest.TestCase):
    def test_msgpack_round_trips_sixteen_bit_containers(self):
        array = [kernel(f"kernel_{i}") for i in range(20)]
        mapping = {f"k{i}": i for i in range(20)}
        for value, tag in ((array, 0xDC), (mapping, 0xDE)):
            encoded = stamp.msgpack_encode(value)
            self.assertEqual(encoded[0], tag)
            decoded, end = stamp.msgpack_decode(encoded)
            self.assertEqual(end, len(encoded))
            self.assertEqual(decoded, value)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def test_stamps_the_declared_size_into_the_named_kernel(self):
        image = code_object(
            [
                kernel("scale_rows", **{".max_flat_workgroup_size": 1024}),
                kernel("other"),
            ]
        )
        stamped, report = stamp.stamp(image, "scale_rows", (256, 1, 1))
        metadata = metadata_of(stamped)
        sizes = [
            entry.get(".reqd_workgroup_size") for entry in metadata["amdhsa.kernels"]
        ]
        self.assertEqual(sizes, [[256, 1, 1], None])
        self.assertEqual(
            report, {"kernels": [{"name": "scale_rows", "state": "stamped"}]}
        )
        # The note table is appended; the note segment and section move to it,
        # the old note bytes are cleared, and everything else stands.
        sh_offset, sh_entry_size, sh_count = stamp._section_headers(image)
        self.assertEqual(stamped[:ELF_HEADER_SIZE], image[:ELF_HEADER_SIZE])
        for index in range(sh_count):
            before = image[sh_offset + index * sh_entry_size :]
            before = before[:sh_entry_size]
            after = stamped[sh_offset + index * sh_entry_size :]
            after = after[:sh_entry_size]
            _, kind, _, _, offset, size = struct.unpack_from("<IIQQQQ", before)
            if kind == stamp.SHT_NOTE:
                self.assertEqual(
                    struct.unpack_from("<QQ", after, 24),
                    (len(image), len(stamped) - len(image)),
                )
                self.assertEqual(stamped[offset : offset + size], bytes(size))
            else:
                self.assertEqual(after, before)
                self.assertEqual(
                    stamped[offset : offset + size], image[offset : offset + size]
                )
        segments = stamp._note_program_headers(stamped)
        self.assertEqual(len(segments), 1)
        header, offset, address, physical, size = segments[0]
        self.assertEqual(
            (offset, address, physical, size),
            (len(image), len(image), len(image), len(stamped) - len(image)),
        )
        self.assertEqual(
            metadata["amdhsa.kernels"][0][".max_flat_workgroup_size"], 1024
        )

    def test_a_segment_address_that_did_not_mirror_its_offset_stays(self):
        image = code_object([kernel("scale_rows")], note_address=0x4000)
        stamped, _ = stamp.stamp(image, "scale_rows", (256, 1, 1))
        _, offset, address, physical, _ = stamp._note_program_headers(stamped)[0]
        self.assertEqual(offset, len(image))
        self.assertEqual((address, physical), (0x4000, 0x4000))
        self.assertEqual(
            metadata_of(stamped)["amdhsa.kernels"][0][".reqd_workgroup_size"],
            [256, 1, 1],
        )

    def test_keeps_every_kernel_and_note_when_no_name_is_given(self):
        other = (b"GNU\x00", 1, b"\x01\x02")
        image = code_object([kernel("a"), kernel("b")], extra_notes=[other])
        stamped, report = stamp.stamp(image, None, (64, 2, 1))
        metadata = metadata_of(stamped)
        self.assertEqual(
            [entry[".reqd_workgroup_size"] for entry in metadata["amdhsa.kernels"]],
            [[64, 2, 1], [64, 2, 1]],
        )
        self.assertEqual([item["state"] for item in report["kernels"]], ["stamped"] * 2)
        names = [name for name, _, _ in stamp.notes_decode(stamped[len(image) :])]
        self.assertEqual(names, [b"GNU\x00", b"AMDGPU\x00"])

    def test_an_equal_declared_size_is_left_alone(self):
        image = code_object(
            [kernel("scale_rows", **{".reqd_workgroup_size": [256, 1, 1]})]
        )
        stamped, report = stamp.stamp(image, "scale_rows", (256, 1, 1))
        self.assertEqual(stamped, image)
        self.assertEqual(
            report, {"kernels": [{"name": "scale_rows", "state": "present"}]}
        )

    def test_a_different_declared_size_is_refused(self):
        image = code_object(
            [kernel("scale_rows", **{".reqd_workgroup_size": [64, 1, 1]})]
        )
        with self.assertRaisesRegex(stamp.StampError, "declares required"):
            stamp.stamp(image, "scale_rows", (256, 1, 1))

    def test_an_unknown_kernel_and_a_bad_size_are_refused(self):
        image = code_object([kernel("scale_rows")])
        with self.assertRaisesRegex(stamp.StampError, "no kernel named"):
            stamp.stamp(image, "missing", (256, 1, 1))
        with self.assertRaisesRegex(stamp.StampError, "three positive"):
            stamp.stamp(image, "scale_rows", (256, 0, 1))
        with self.assertRaisesRegex(stamp.StampError, "three positive"):
            stamp.stamp(image, "scale_rows", (256, 1))

    def test_an_image_without_a_metadata_note_is_refused(self):
        with self.assertRaisesRegex(stamp.StampError, "not an ELF"):
            stamp.stamp(b"\x01\x02\x03", "k", (1, 1, 1))
        header_only = code_object([])[:ELF_HEADER_SIZE]
        with self.assertRaisesRegex(stamp.StampError, "out of range"):
            stamp.stamp(header_only, "k", (1, 1, 1))

    def test_main_writes_the_stamped_object_and_a_report(self):
        source = self.directory / "compiled.co"
        output = self.directory / "stamped.co"
        source.write_bytes(code_object([kernel("scale_rows")]))
        completed = subprocess.run(
            [
                sys.executable,
                Path(stamp.__file__).resolve().as_posix(),
                str(source),
                str(output),
                "--kernel",
                "scale_rows",
                "--workgroup-size",
                "256,1,1",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(
            json.loads(completed.stdout),
            {"kernels": [{"name": "scale_rows", "state": "stamped"}]},
        )
        self.assertEqual(
            metadata_of(output.read_bytes())["amdhsa.kernels"][0][
                ".reqd_workgroup_size"
            ],
            [256, 1, 1],
        )


if __name__ == "__main__":
    unittest.main()
