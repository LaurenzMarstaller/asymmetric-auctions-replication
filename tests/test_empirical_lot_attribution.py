"""Check the notebook's lot matching on explicit procurement-record examples."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd


class LotAttributionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        notebook = Path(__file__).resolve().parents[1] / "empirical/empirical.ipynb"
        cells = json.loads(notebook.read_text())["cells"]
        cls.code = "\n".join(
            "".join(cell["source"]) for cell in cells
            if cell.get("id") in ("preparation-lot-labels", "preparation-lot-attribution")
        )

    def row(self, notice="notice", award="award", **changes):
        row = dict(
            YEAR="2015", ID_NOTICE_CAN=notice, ID_AWARD=award,
            ISO_COUNTRY_CODE="PL", CPV="33600000", ID_LOT="1",
            ID_LOT_AWARDED="1", LOTS_NUMBER="1", INFO_ON_NON_AWARD="",
            CANCELLED="0", AWARD_VALUE_EURO="100", AWARD_EST_VALUE_EURO="120",
            NUMBER_OFFERS="3", NUMBER_TENDERS_SME="1", B_CONTRACTOR_SME="Y",
        )
        return dict(row, **changes)

    def run_rows(self, rows):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "polish.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            scope = dict(pd=pd, np=np, polish_file=path)
            with contextlib.redirect_stdout(io.StringIO()):
                exec(self.code, scope)
            return scope

    def test_normalization_and_missing_reference(self):
        result = self.run_rows([
            self.row(ID_LOT=" LOT 001.", ID_LOT_AWARDED="1"),
            self.row(ID_LOT="1", ID_LOT_AWARDED=""),
        ])
        self.assertEqual(result["lot_keys"], [("2015", "notice", "award", "1")])
        self.assertEqual(len(result["lot_source_rows"]), 2)  # Keep both source representations.

    def test_multi_lot_award_is_not_split_into_observations(self):
        result = self.run_rows([
            self.row(ID_LOT=str(lot), ID_LOT_AWARDED="1-3", LOTS_NUMBER="3")
            for lot in (1, 2, 3)
        ])
        self.assertEqual(result["reference_map"]["1-3"][0], ("1", "2", "3"))
        self.assertEqual(result["lot_keys"], [])
        self.assertTrue(result["lot_source_rows"].empty)

    def test_multiple_or_unresolved_outcomes_are_excluded(self):
        for rows in [
            [self.row(award="A"), self.row(award="B")],
            [self.row(), self.row(ID_LOT_AWARDED="99")],
            [self.row(), self.row(award="", INFO_ON_NON_AWARD="PROCUREMENT_UNSUCCESSFUL")],
        ]:
            with self.subTest(rows=rows):
                self.assertEqual(self.run_rows(rows)["lot_keys"], [])

    def test_undivided_notice_requires_reported_lot_count(self):
        for count, retained in [("0", True), ("1", True), ("", False), ("2", False)]:
            with self.subTest(count=count):
                result = self.run_rows([self.row(ID_LOT="", ID_LOT_AWARDED="", LOTS_NUMBER=count)])
                self.assertEqual(bool(result["lot_keys"]), retained)
                if retained:
                    self.assertEqual(result["lot_keys"][0][-1], "__UNDIVIDED__")

    def test_literal_section_label_takes_precedence_over_range_parsing(self):
        result = self.run_rows([self.row(ID_LOT="1-3", ID_LOT_AWARDED="1-3")])
        self.assertEqual(result["lot_keys"], [("2015", "notice", "award", "1-3")])

    def test_reference_can_supply_lot_when_section_is_missing(self):
        result = self.run_rows([self.row(ID_LOT="", ID_LOT_AWARDED="7")])
        self.assertEqual(result["lot_keys"][0][-1], "7")

    def test_cancelled_invalid_and_conflicting_outcomes_are_excluded(self):
        result = self.run_rows([
            self.row(notice="cancelled", CANCELLED="1"),
            self.row(notice="bad_payment", AWARD_VALUE_EURO="0"),
            self.row(notice="conflict", AWARD_VALUE_EURO="100"),
            self.row(notice="conflict", AWARD_VALUE_EURO="200"),
            self.row(notice="bad_winner", NUMBER_TENDERS_SME="0"),
            self.row(notice="valid"),
        ])
        self.assertEqual(result["lot_keys"], [("2015", "valid", "award", "1")])

    def test_conflicting_notice_years_still_raise(self):
        with self.assertRaisesRegex(ValueError, "Conflicting year/country"):
            self.run_rows([self.row(), self.row(YEAR="2016")])


if __name__ == "__main__":
    unittest.main()
