"""Experimental GB20x fan-stop power fields on generated ROMs only."""
import os
from pathlib import Path
import struct
import tempfile
import unittest

from test_cli import CliCallMixin
from test_extended_fields import descriptors, repair_fixture, synthetic_blackwell
from nvidia_vbios.editor import edit, import_fields, save
from nvidia_vbios.editor.sections import field_section, opt_in_field_keys
from nvidia_vbios.gui.presentation import display_units, field_label
from nvidia_vbios.rom import from_bytes, load, VbiosError
from nvidia_vbios.rom.image import backend


LOW = 'fan_1_zero_rpm_low_power_w'
HIGH = 'fan_1_zero_rpm_high_power_w'
EXTRA = 'fan_extra_2_zero_rpm_low_power_w'


class FanStopPowerTests(CliCallMixin, unittest.TestCase):
    def setUp(self):
        blob = bytearray(synthetic_blackwell(fans=True))
        table = backend(from_bytes(blob)).fan_coolers()
        self.at = table['policy_offset'] + 4
        for i, role in ((0, 1), (1, 1), (4, 0), (5, 2)):
            at = self.at + 51 * i
            blob[at + 1] = role
            blob[at + 50] = 0x17 if i < 4 else 0x07
        self.image = from_bytes(repair_fixture(blob))

    def test_fields_and_visibility(self):
        fields = descriptors(self.image)
        keys = {k for k in fields if '_zero_rpm_' in k and k.endswith('_power_w')}
        self.assertEqual(len(keys), 8)
        self.assertEqual({fields[k]['fan_policy'] for k in keys}, {0, 1, 4, 5})
        self.assertEqual((fields[LOW]['current'], fields[HIGH]['current']), (90, 100))
        self.assertEqual(keys & opt_in_field_keys({'fields': list(fields.values())}), keys)
        for key in keys:
            f = fields[key]
            self.assertTrue(f['experimental'] and f['editable'])
            self.assertEqual((field_section(f), display_units(f), f['stored_units']), ('fans', 'W', 'mW'))
            self.assertIn('experimental', field_label(f))

    def test_equal_entries_are_independent_and_save_reparses(self):
        changes = {LOW: '60.001', EXTRA: 70}
        result = edit(self.image, changes)
        expected = bytearray(self.image.blob)
        struct.pack_into('<I', expected, self.at + 34, 60001)
        struct.pack_into('<I', expected, self.at + 51 * 5 + 34, 70000)
        self.assertEqual(result.image.blob, repair_fixture(expected))
        with tempfile.TemporaryDirectory() as folder:
            for name, item in [('edit', result), ('same', edit(self.image, {}))]:
                path = Path(folder) / (name + '.rom')
                save(item, path)
                reread = load(path)
                self.assertTrue(backend(reread).integrity()['valid'])
                if name == 'same':
                    self.assertEqual(reread.blob, self.image.blob)
                else:
                    fields = descriptors(reread)
                    self.assertEqual((fields[LOW]['current'], fields[EXTRA]['current']), (60.001, 70))
                    self.assertEqual(fields['fan_2_zero_rpm_low_power_w']['current'], 90)

    def test_cli_dry_run(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'source.rom'
            path.write_bytes(self.image.blob)
            code, report = self.call(['fields', str(path)])
            self.assertEqual(code, 0)
            self.assertIn(LOW, {f['key'] for f in report['result']['fields']})
            code, report = self.call(['edit', str(path), '--set', LOW + '=60', '--dry-run'])
            self.assertEqual(code, 0)
            self.assertEqual([f['field'] for f in report['result']['affected_fields']], [LOW])
            self.assertEqual(os.listdir(folder), ['source.rom'])
            self.assertEqual(path.read_bytes(), self.image.blob)

    def test_bounds_and_exact_encoding(self):
        fields = descriptors(edit(self.image, {LOW: 45, HIGH: '65.123'}).image)
        self.assertEqual(fields[LOW]['bounds']['maximum'], 65.122)
        for changes in [{LOW: v} for v in (0, -1, 'NaN', 'Inf', '1.0001', True, 100, '60W')] + [
                {HIGH: 101}, {HIGH: 89}, {LOW: 65, HIGH: 65}, {LOW: 65, HIGH: 64},
                {LOW: 60, 'fan_channels': 1}, {LOW: 60, 'fan_zero_rpm': 0}]:
            with self.subTest(changes=changes), self.assertRaises(VbiosError):
                edit(self.image, changes)

    def test_unknown_blocks_and_roles_read_only(self):
        for offset, value in ((46, 255), (46, 1), (42, 0), (44, 0), (50, 0x13), (51 * 5 + 1, 0)):
            blob = bytearray(self.image.blob)
            blob[self.at + offset] = value
            image = from_bytes(repair_fixture(blob))
            self.assertFalse(descriptors(image)[LOW]['editable'])
            with self.assertRaises(VbiosError):
                edit(image, {LOW: 60})

    def test_import_does_not_assume_same_sensor(self):
        donor = edit(self.image, {LOW: 60}).image
        report, _ = import_fields(self.image, donor, ['fans'], include_opt_in=True, dry_run=True)
        self.assertNotIn(LOW, report['changes'])
