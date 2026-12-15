from notebook_helpers import empirical_notebook
import ast
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import pytest

NOTEBOOK = Path(__file__).parents[1] / "empirical/empirical.ipynb"


def sources():
    return {
        c["id"]: "".join(c["source"]) for c in empirical_notebook("exploration")["cells"] if c["cell_type"] == "code"
    }


# Source schema belongs to the visible exploration notebook.
CAN_COLUMNS = next(ast.literal_eval(n.value) for n in ast.parse(sources()["read-data"]).body
                   if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "COLUMNS" for t in n.targets))


def base(**changes):
    r = dict.fromkeys(CAN_COLUMNS, "")
    r.update(
        YEAR="2020",
        ID_NOTICE_CAN="10",
        ID_AWARD="1",
        ISO_COUNTRY_CODE="PL",
        CPV="33600000",
        CANCELLED="0",
        NUMBER_OFFERS="3",
        NUMBER_TENDERS_SME="1",
        B_CONTRACTOR_SME="Y",
        AWARD_VALUE_EURO="100",
        AWARD_EST_VALUE_EURO="1000",
        TOP_TYPE="OPE",
        B_FRA_AGREEMENT="N",
        B_FRA_CONTRACT="N",
        B_AWARDED_TO_A_GROUP="N",
        WIN_NAME="Supplier",
        CRIT_CODE="L",
        ID_TYPE="3",
        LOTS_NUMBER="1",
        TYPE_OF_CONTRACT="U",
    )
    r.update(changes)
    return r


def test_exploration_imports_only_standard_and_basic_data_libraries():
    allowed = {"pathlib", "hashlib", "json", "os", "shutil", "tempfile", "urllib", "zipfile", "numpy", "pandas", "matplotlib", "re", "collections", "sys"}
    for source in sources().values():
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                assert all(n.name.split(".")[0] in allowed for n in node.names)
            elif isinstance(node, ast.ImportFrom):
                assert node.module.split(".")[0] in allowed or (node.module == "heterogeneous_auctions.replication_reporting" and [n.name for n in node.names] == ["notebook_source_sha256"])


def test_preparation_always_rebuilds_from_archives_and_ignores_processed_files(tmp_path):
    import os
    import shutil
    import tempfile

    path = tmp_path / "source.zip"
    rows = [
        base(),
        base(AWARD_VALUE_EURO="100.0"),
        base(ID_AWARD="2", AWARD_VALUE_EURO="200"),
        base(ID_AWARD="2", AWARD_VALUE_EURO="300"),
        base(ID_AWARD="", ID_NOTICE_CAN="20"),
    ]
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("rows.csv", pd.DataFrame(rows).to_csv(index=False))
    scope = dict(
        pd=pd,
        np=np,
        Path=Path,
        os=os,
        shutil=shutil,
        tempfile=tempfile,
        zipfile=zipfile,
        json=json,
        OUT=tmp_path,
        DATA=tmp_path,
        award_paths=[path],
        display=lambda *x: None,
    )
    exec(compile(sources()["read-data"], "read-data", "exec"), scope)
    assert scope["source_counts"]["Distinct award IDs"] == 2
    assert scope["source_counts"]["Rows without award ID"] == 1
    awards = scope["awards"].set_index("ID_AWARD")
    assert awards.loc[1, "AWARD_VALUE_EURO"] == 100
    assert pd.isna(awards.loc[2, "AWARD_VALUE_EURO"])
    assert len(pd.read_csv(scope["polish_file"])) == 5
    assert not (tmp_path / "awards.csv.gz").exists()
    for name in ["awards.csv.gz", "polish_source_rows.csv.gz", "source_counts.json"]:
        (tmp_path / name).write_text("obsolete processed file")
    rows.append(base(ID_AWARD="3", AWARD_VALUE_EURO="400"))
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("rows.csv", pd.DataFrame(rows).to_csv(index=False))
    scope["derived_workspace"].cleanup()
    exec(compile(sources()["read-data"], "read-fresh-again", "exec"), scope)
    assert len(scope["awards"]) == 3
    assert scope["awards"].set_index("ID_AWARD").loc[3, "AWARD_VALUE_EURO"] == 400
    assert len(pd.read_csv(scope["polish_file"])) == 6
    assert (tmp_path / "awards.csv.gz").read_text() == "obsolete processed file"
    scope["derived_workspace"].cleanup()


@pytest.fixture
def reporting_scope(tmp_path):
    import os
    import shutil
    import tempfile

    workspaces = []

    def read(rows):
        path = tmp_path / "award_source.zip"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("awards.csv", pd.DataFrame(rows).to_csv(index=False))
        scope = dict(
            pd=pd, np=np, Path=Path, os=os, shutil=shutil, tempfile=tempfile,
            zipfile=zipfile, json=json, OUT=tmp_path, DATA=tmp_path,
            award_paths=[path], display=lambda *args: None,
        )
        try:
            exec(compile(sources()["read-data"], "reporting-read", "exec"), scope)
            exec(compile(sources()["completeness"], "reporting-completeness", "exec"), scope)
        finally:
            if "derived_workspace" in scope:
                workspaces.append(scope["derived_workspace"])
        return scope

    yield read
    for workspace in workspaces:
        workspace.cleanup()


def test_reporting_does_not_complete_awards_from_complementary_rows(reporting_scope):
    scope = reporting_scope([
        base(), base(),  # Agreeing copies count once.
        base(ID_AWARD="2", NUMBER_OFFERS="", NUMBER_TENDERS_SME=""),
        base(ID_AWARD="2", AWARD_VALUE_EURO=""),
        base(ID_AWARD="3", AWARD_VALUE_EURO=""),
        base(ID_AWARD="", ID_NOTICE_CAN="20"),
    ])
    awards = scope["awards"].set_index("ID_AWARD")
    assert set(awards.index) == {1, 2, 3}
    assert scope["source_counts"]["Distinct award IDs"] == 3
    assert scope["source_counts"]["Rows without award ID"] == 1
    assert awards.complete.to_dict() == {1: True, 2: False, 3: False}
    assert pd.isna(awards.loc[2, "AWARD_VALUE_EURO"])
    assert pd.isna(awards.loc[2, "NUMBER_OFFERS"])
    assert pd.isna(awards.loc[2, "NUMBER_TENDERS_SME"])
    # Incomplete awards remain in the reporting denominator.
    assert scope["overview"].loc["complete", "share"] == pytest.approx(1 / 3)


@pytest.mark.parametrize("field,other", [
    ("AWARD_VALUE_EURO", ""),
    ("AWARD_VALUE_EURO", "invalid"),
    ("AWARD_VALUE_EURO", "inf"),
    ("NUMBER_OFFERS", ""),
    ("NUMBER_TENDERS_SME", "2"),
    ("B_CONTRACTOR_SME", ""),
    ("B_CONTRACTOR_SME", "N"),
])
def test_reporting_requires_consistent_complete_outcome_fields(reporting_scope, field, other):
    scope = reporting_scope([base(), base(**{field: other})])
    awards = scope["awards"]
    assert len(awards) == 1
    assert not awards.complete.iloc[0]
    if field in {"AWARD_VALUE_EURO", "NUMBER_OFFERS", "NUMBER_TENDERS_SME"}:
        assert pd.isna(awards[field].iloc[0])
    else:
        assert awards[field].iloc[0] not in {"Y", "N"}


def test_reporting_conflicting_award_status_is_not_reclassified_as_awarded(reporting_scope):
    scope = reporting_scope([
        base(),
        base(INFO_ON_NON_AWARD="PROCUREMENT_UNSUCCESSFUL"),
        base(ID_AWARD="2", INFO_ON_NON_AWARD="PROCUREMENT_UNSUCCESSFUL"),
        base(ID_AWARD="3"),
    ])
    awards = scope["awards"].set_index("ID_AWARD")
    assert len(awards) == 3
    assert awards.loc[1, "INFO_ON_NON_AWARD"] != ""
    assert not awards.loc[1, "reported_award"]
    assert not awards.loc[1, "complete"]
    assert scope["reporting_totals"]["reported_awards_noncancelled"] == 1
    assert scope["reporting_totals"]["explicit_unsuccessful"] == 1


@pytest.mark.parametrize("field,other", [("YEAR", "2021"), ("ID_NOTICE_CAN", "20")])
def test_reporting_rejects_reuse_of_award_id_across_source_keys(reporting_scope, field, other):
    with pytest.raises(AssertionError, match="Award ID reused across notices"):
        reporting_scope([base(), base(**{field: other})])


def test_visible_candidate_screens(tmp_path):
    rows = [
        base(),
        base(ID_AWARD="2", CRIT_CODE="M", CRIT_PRICE_WEIGHT="60%"),
        base(ID_AWARD="3", CRIT_CODE="M", CRIT_PRICE_WEIGHT="40"),
        base(ID_AWARD="4", B_AWARDED_TO_A_GROUP="Y"),
        base(ID_AWARD="5", TOP_TYPE="RES"),
        base(ID_AWARD="6", B_FRA_AGREEMENT="Y"),
        base(ID_AWARD="7", CRIT_CODE=""),
        base(ID_AWARD="8", CRIT_CODE="M", CRIT_PRICE_WEIGHT=""),
        base(ID_AWARD="9", B_ELECTRONIC_AUCTION="Y"),
        base(ID_AWARD="10", CRIT_CODE="M", CRIT_PRICE_WEIGHT="invalid"),
        base(ID_AWARD="11", ID_TYPE="6"),
    ]
    for row in rows:
        row["ID_NOTICE_CAN"] = row["ID_AWARD"]
    path = tmp_path / "polish.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    scope = dict(pd=pd, np=np, Path=Path, polish_file=path, OUT=tmp_path, DATA=tmp_path, CPVS=["336", "331"], display=lambda *x: None)
    scope["COLUMNS"] = CAN_COLUMNS
    exec(compile(sources()["lot-attribution"], "lot-attribution", "exec"), scope)
    exec(compile(sources()["sample-filters"], "sample-filters", "exec"), scope)
    assert set(scope["frame"].ID_AWARD) == {"1", "2", "7", "8", "11"}


def test_bid_count_source_audit_exposes_missing_ids_and_unknown_counts(tmp_path):
    rows = [
        base(NUMBER_OFFERS="0"),
        base(ID_AWARD="", NUMBER_OFFERS="0"),
        base(ID_AWARD="", NUMBER_OFFERS=""),
        base(ID_AWARD="2", NUMBER_OFFERS="", INFO_ON_NON_AWARD="PROCUREMENT_UNSUCCESSFUL"),
        base(ID_AWARD="3", CPV="33100000", NUMBER_OFFERS="2"),
        base(ID_AWARD="4", CPV="33100000", NUMBER_OFFERS="1.5"),
        base(ID_AWARD="5", ISO_COUNTRY_CODE="DE", NUMBER_OFFERS="0"),
        base(ID_AWARD="6", CPV="45200000", NUMBER_OFFERS="0"),
    ]
    path = tmp_path / "polish_source.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    scope = dict(pd=pd, np=np, polish_file=path, OUT=tmp_path,
                 CPVS=["336", "331"], display=lambda *args: None)
    exec(compile(sources()["bid-count-source-audit"], "source-audit", "exec"), scope)
    counts = scope["bid_count_source_audit"].source_rows
    assert counts.sum() == 6
    assert counts.loc[("336", "missing", "no_non_award_code", "reported_zero")] == 1
    assert counts.loc[("336", "missing", "no_non_award_code", "missing_or_invalid")] == 1
    assert counts.loc[("336", "nonempty", "PROCUREMENT_UNSUCCESSFUL", "missing_or_invalid")] == 1
    assert counts.loc[("331", "nonempty", "no_non_award_code", "reported_positive")] == 1
    assert counts.loc[("331", "nonempty", "no_non_award_code", "missing_or_invalid")] == 1
    assert (tmp_path / "total_bid_source_audit.csv").is_file()


def test_bid_count_population_uses_polish_industries_before_research_screens(tmp_path):
    awards = pd.DataFrame([
        base(NUMBER_OFFERS="0", NUMBER_TENDERS_SME="", AWARD_VALUE_EURO="", B_CONTRACTOR_SME=""),
        base(ID_AWARD="2", NUMBER_OFFERS="1", TOP_TYPE="RES", B_FRA_AGREEMENT="Y"),
        base(ID_AWARD="3", NUMBER_OFFERS="200", WIN_NAME=""),
        base(ID_AWARD="4", CPV="33100000", NUMBER_OFFERS="0", CANCELLED="1"),
        base(ID_AWARD="5", CPV="33100000", NUMBER_OFFERS="1", AWARD_EST_VALUE_EURO="999"),
        base(ID_AWARD="6", ISO_COUNTRY_CODE="DE", NUMBER_OFFERS="0"),
        base(ID_AWARD="7", CPV="45200000", NUMBER_OFFERS="0"),
    ])
    for field in ["sme_recorded", "complete", "complete_estimate"]:
        awards[field] = False
    scope = dict(pd=pd, np=np, awards=awards, cpv=awards.CPV,
                 CPVS=["336", "331"], OUT=tmp_path, display=lambda *args: None,
                 n=None, s=None, valid_counts=None, compatible_winner=None)
    for cell_id in ["poland-overview", "bid-count-tables"]:
        exec(compile(sources()[cell_id], cell_id, "exec"), scope)
    assert set(scope["bid_count_population"].ID_AWARD) == {"1", "2", "3", "4", "5"}
    assert set(scope["bid_count_sample"].ID_AWARD) == {"1", "2", "3", "4", "5"}
    counts = scope["bid_count_distribution"]
    assert counts.loc[0].to_dict() == {"336": 1, "331": 1}
    assert counts.loc[1].to_dict() == {"336": 1, "331": 1}
    assert counts.loc[200, "336"] == 1  # No estimation-sample upper bound.
    assert scope["bid_count_coverage"].all_award_records.to_dict() == {"336": 3, "331": 2}
    cell_ids = [c["id"] for c in empirical_notebook("exploration")["cells"]]
    assert cell_ids.index("poland-overview") < cell_ids.index("bid-count-tables")
    assert cell_ids.index("bid-count-distribution") < cell_ids.index("lot-attribution")


def test_bid_count_distribution_keeps_full_tail_and_reports_unavailable_counts(tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    monkeypatch.setattr(plt, "show", lambda: None)
    population = pd.DataFrame(dict(
        ID_AWARD=range(15), cpv3=["336"] * 12 + ["331"] * 3,
        NUMBER_OFFERS=[0, 1, 1, 2, 11, 100, 999, np.nan, -1, 1.5, np.inf, "bad", 1, 10, ""],
    ))
    scope = dict(pd=pd, np=np, plt=plt, PercentFormatter=PercentFormatter,
                 bid_count_population=population, CPVS=["336", "331"],
                 OUT=tmp_path, FIG=tmp_path, display=lambda *args: None)
    for cell_id in ["bid-count-tables", "bid-count-distribution"]:
        exec(compile(sources()[cell_id], cell_id, "exec"), scope)
    counts = scope["bid_count_distribution"]
    assert counts.loc[0, "336"] == 1
    assert counts.loc[0, "331"] == 0
    assert counts.loc[1, "336"] == 2
    assert counts.loc[999, "336"] == 1
    assert counts.to_numpy().sum() == 9
    assert scope["bid_count_plot"].loc["11+", "336"] == 3
    # Three missing/non-numeric counts join zero, but negative, fractional,
    # and infinite numeric counts remain excluded from the display.
    assert scope["bid_count_plot"].to_numpy().sum() == 12
    assert scope["bid_count_plot"].loc["0"].to_dict() == {"336": 3, "331": 1}
    assert scope["bid_count_plot_shares"].loc["0", "336"] == pytest.approx(3 / 9)
    np.testing.assert_allclose(scope["bid_count_shares"].sum(), 1)
    assert scope["bid_count_shares"].loc[0, "336"] == pytest.approx(1 / 7)
    exported = pd.read_csv(tmp_path / "total_bid_distribution.csv")
    assert exported.records.sum() == 9
    assert set(exported.total_bids) == set(range(12)) | {100, 999}
    coverage = pd.read_csv(tmp_path / "total_bid_coverage.csv", index_col="cpv3")
    assert coverage.all_award_records.to_dict() == {336: 12, 331: 3}
    assert coverage.missing_or_invalid_bid_counts.to_dict() == {336: 5, 331: 1}
    assert coverage.missing_bid_counts.to_dict() == {336: 2, 331: 1}
    assert coverage.reported_zero_bid_counts.to_dict() == {336: 1, 331: 0}
    display_export = pd.read_csv(tmp_path / "total_bid_distribution_zero_or_missing.csv")
    assert display_export.records.sum() == 12
    assert display_export[display_export.total_bids.eq(0)].records.sum() == 4
    assert (tmp_path / "total_bid_distribution.png").stat().st_size > 0
    plt.close("all")
    scope["bid_count_population"] = population[population.cpv3.eq("336")]
    with pytest.raises(ValueError, match="No valid bid counts available"):
        exec(compile(sources()["bid-count-tables"], "bid-count-tables", "exec"), scope)


def test_shared_sample_admits_missing_m_weights_but_excludes_electronic_auctions(tmp_path):
    rows = [
        base(CRIT_CODE="M", CRIT_PRICE_WEIGHT=""),
        base(CRIT_CODE="M", CRIT_PRICE_WEIGHT="40"),
        base(CRIT_CODE="M", CRIT_PRICE_WEIGHT="invalid"),
        base(B_ELECTRONIC_AUCTION="Y", ID_TYPE="6"),
        base(B_DYN_PURCH_SYST="Y"),
    ]
    for i, row in enumerate(rows, 1):
        row["ID_AWARD"] = row["ID_NOTICE_CAN"] = str(i)
    path = tmp_path / "source_rows.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    scope = dict(pd=pd, np=np, Path=Path, polish_file=path, OUT=tmp_path,
                 DATA=tmp_path, CPVS=["336", "331"], COLUMNS=CAN_COLUMNS,
                 display=lambda *args: None)
    for cell in ("lot-attribution", "sample-filters"):
        exec(compile(sources()[cell], cell, "exec"), scope)
    assert set(scope["frame"].ID_AWARD) == {"1"}


def test_all_representations_must_resolve_and_agree_before_section_selection(tmp_path):
    rows = []
    for award, extra in enumerate([{"B_AWARDED_TO_A_GROUP": "Y"}, {"AWARD_EST_VALUE_EURO": ""},
                                   {"ID_LOT_AWARDED": "unparsed reference"}, {}], 1):
        primary = base(ID_NOTICE_CAN=str(award), ID_AWARD=str(award), ID_LOT="1", ID_LOT_AWARDED="1")
        rows.extend([primary, dict(primary, ID_LOT="2", **extra)])
    rows.extend([base(ID_NOTICE_CAN="5", ID_AWARD="5"),
                 base(ID_NOTICE_CAN="5", ID_AWARD="5", ID_LOT_AWARDED="unparsed reference"),
                 base(ID_NOTICE_CAN="6", ID_AWARD="6", ID_LOT="named section", ID_LOT_AWARDED="named section")])
    path = tmp_path / "source.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    scope = dict(pd=pd, np=np, polish_file=path, OUT=tmp_path, DATA=tmp_path,
                 CPVS=["336", "331"], COLUMNS=CAN_COLUMNS, display=lambda *args: None)
    for cell in ("lot-attribution", "sample-filters"):
        exec(compile(sources()[cell], cell, "exec"), scope)
    assert set(scope["keys"].ID_AWARD) == {"1", "2", "4", "6"}
    assert scope["frame"].set_index("ID_AWARD").lot_id.to_dict() == {"4": "1", "6": "NAMED SECTION"}


def test_visible_lot_attribution_matches_reference(tmp_path):
    rows = [
        base(ID_LOT="1", ID_LOT_AWARDED="1"),
        base(ID_LOT="1", ID_LOT_AWARDED="1"),  # repeated source representation
        base(ID_NOTICE_CAN="20", ID_AWARD="2", ID_LOT="1", ID_LOT_AWARDED="1,2"),
        base(ID_NOTICE_CAN="20", ID_AWARD="2", ID_LOT="2", ID_LOT_AWARDED="1,2"),
        base(ID_NOTICE_CAN="30", ID_AWARD="3", ID_LOT="1", ID_LOT_AWARDED="1"),
        base(ID_NOTICE_CAN="30", ID_AWARD="4", ID_LOT="1", ID_LOT_AWARDED="1"),
        base(ID_NOTICE_CAN="40", ID_AWARD="5", ID_LOT="LOT 01", ID_LOT_AWARDED="1"),
        base(ID_NOTICE_CAN="50", ID_AWARD="6", ID_LOT="1", ID_LOT_AWARDED="part of contract"),
        base(ID_NOTICE_CAN="60", ID_AWARD="7"),  # explicitly undivided
        base(ID_NOTICE_CAN="70", ID_AWARD="8", INFO_ON_NON_AWARD="PROCUREMENT_UNSUCCESSFUL"),
        base(ID_NOTICE_CAN="80", ID_AWARD="9", ID_LOT="1", ID_LOT_AWARDED="1"),
        base(ID_NOTICE_CAN="80", ID_AWARD="9", ID_LOT="1", ID_LOT_AWARDED="1", NUMBER_OFFERS="4"),
    ]
    d = pd.DataFrame(rows)
    path = tmp_path / "source.csv"
    d.to_csv(path,index=False)
    scope = dict(pd=pd,np=np,polish_file=path)
    exec(compile(sources()["lot-attribution"], "lot-attribution", "exec"),scope)
    actual=set(scope["keys"].itertuples(index=False,name=None))
    assert len(actual) == 3
    assert {r[2] for r in actual} == {"1","5","7"}


def test_award_only_sample_keeps_distinct_records_and_collapses_csv_copies(tmp_path):
    # No competition references or external notices are supplied. Equal outcome
    # fields do not authorize merging different reported award records.
    rows = [
        base(ID_NOTICE_CAN="10", ID_AWARD="1"),
        base(ID_NOTICE_CAN="10", ID_AWARD="1"),
        base(ID_NOTICE_CAN="20", ID_AWARD="2"),
        # A blank label with several outcomes in one notice is still unresolved.
        base(ID_NOTICE_CAN="30", ID_AWARD="3"),
        base(ID_NOTICE_CAN="30", ID_AWARD="4"),
    ]
    path = tmp_path / "award_rows.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    scope = dict(pd=pd, np=np, Path=Path, polish_file=path, OUT=tmp_path,
                 DATA=tmp_path, CPVS=["336", "331"], COLUMNS=CAN_COLUMNS,
                 display=lambda *args: None)
    for cell in ("lot-attribution", "sample-filters"):
        exec(compile(sources()[cell], cell, "exec"), scope)
    sample = pd.read_csv(tmp_path / "competitive_frame.csv.gz", dtype=str)
    assert set(sample.ID_AWARD) == {"1", "2"}
    assert sample.ID_AWARD.is_unique
    assert set(sample.lot_id) == {"__UNDIVIDED__"}
    assert "procurement_notice_id" not in sample
    assert "observation_id" not in sample


def test_selection_table_tracks_unique_awards_through_cell_threshold(tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda: None)

    def record(award, cpv="33600000", **changes):
        return base(ID_AWARD=str(award), ID_NOTICE_CAN=str(1000 + award),
                    CPV=cpv, NUMBER_OFFERS="2", **changes)

    rows = [record(i, "33100000") for i in range(1, 101)]
    rows += [record(i) for i in range(101, 200)]
    rows += [rows[0].copy()]  # An exact CSV duplicate must not inflate any stage.
    rows += [
        record(200, ID_LOT="1", ID_LOT_AWARDED="1,2"),
        record(200, ID_LOT="2", ID_LOT_AWARDED="1,2"),
        record(201, ID_LOT="1", ID_LOT_AWARDED="1"),
        record(202, ID_LOT="1", ID_LOT_AWARDED="1"),
        record(203, CANCELLED="1"),
        record(204),
        record(205),
        record(205, AWARD_EST_VALUE_EURO="2000"),
        record(206, TOP_TYPE="RES"),
        record(207, AWARD_EST_VALUE_EURO="999"),
    ]
    # Two awards claim the same lot in one notice; the count-missing award is
    # distinct from the otherwise valid award with inconsistent source estimates.
    for row in rows:
        if row["ID_AWARD"] in {"201", "202"}:
            row["ID_NOTICE_CAN"] = "9000"
        if row["ID_AWARD"] == "204":
            row["NUMBER_OFFERS"] = ""
    path = tmp_path / "polish_awards.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    scope = dict(pd=pd, np=np, Path=Path, plt=plt, polish_file=path,
                 OUT=tmp_path, DATA=tmp_path, FIG=tmp_path,
                 CPVS=["336", "331"], COLUMNS=CAN_COLUMNS,
                 display=lambda *args: None)
    for cell in ("lot-attribution", "sample-filters", "pre-cell-counts"):
        exec(compile(sources()[cell], cell, "exec"), scope)
    flow = pd.read_csv(tmp_path / "selection_flow.csv")
    assert flow.iloc[0][["331", "336"]].to_dict() == {"331": 100, "336": 107}
    assert flow.iloc[-1][["331", "336"]].to_dict() == {"331": 100, "336": 0}
    assert "100" in flow.iloc[-1].stage
    for cpv in ("331", "336"):
        expected_losses = -flow[cpv].diff().fillna(0)
        assert expected_losses.ge(0).all()
        np.testing.assert_array_equal(flow[f"{cpv}_excluded"], expected_losses)
        assert flow[f"{cpv}_excluded"].sum() == flow[cpv].iloc[0] - flow[cpv].iloc[-1]
    # The cell threshold belongs to distribution estimation; the 99-record
    # pharmaceutical cell is still available for the homogenization regression.
    sample = pd.read_csv(tmp_path / "competitive_frame.csv.gz", dtype=str)
    assert set(sample.ID_AWARD) == {str(i) for i in range(1, 200)}
    assert sample.cpv3.value_counts().to_dict() == {"331": 100, "336": 99}
    assert sample.ID_AWARD.is_unique
    assert not (tmp_path / "polish_sample_comparison.csv").exists()
    plt.close("all")


def test_analysis_only_loads_shared_sample(tmp_path):
    nb=empirical_notebook("analysis")
    code="\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"]=="code")
    assert 'SAMPLE_DIR = EMPIRICAL / "data"' in code
    assert 'ted_analysis' not in code
    assert 'prepare_records(' not in code
    assert 'price_ok =' not in code
    # Only the shared lot data are available: counts must be computed from them.
    pd.DataFrame(dict(
        cpv3=["336", "336", "331", "450"], YEAR="2020",
        ID_NOTICE_CAN=["1", "1", "2", "3"], lot_id=["1", "2", "1", "1"],
        ID_AWARD=["10", "11", "12", "13"],
        B_ELECTRONIC_AUCTION=["N", "", "N", "N"],
        n1=[1, 2, 1, 1], n2=[1, 1, 2, 1],
    )).to_csv(tmp_path / "competitive_frame.csv.gz", index=False)
    sample = next("".join(c["source"]) for c in nb["cells"] if c.get("id") == "sample")
    scope = dict(pd=pd, hashlib=hashlib, SAMPLE_DIR=tmp_path, CPVS=["336", "331"], display=lambda *args:None)
    exec(compile(sample, "analysis-sample", "exec"), scope)
    assert scope["sample_counts"].lots.to_dict() == {"331":1, "336":2}
    assert scope["sample_counts"].notices.to_dict() == {"331":1, "336":1}
    stale = scope["frame"].copy()
    stale.loc[0, "B_ELECTRONIC_AUCTION"] = "Y"
    stale.to_csv(tmp_path / "competitive_frame.csv.gz", index=False)
    with pytest.raises(AssertionError, match="Rerun exploration to exclude electronic auctions"):
        exec(compile(sample, "analysis-sample", "exec"), scope)


def test_two_empirical_notebooks_are_valid_and_compile():
    root = Path(__file__).resolve().parents[1]
    for name in ["exploration", "analysis"]:
        nb = empirical_notebook(name)
        import nbformat
        nbformat.validate(nbformat.from_dict(nb))
        for c in nb["cells"]:
            if c["cell_type"] == "code":
                # Local interactive execution is allowed; generated outputs must not be committed.
                compile("".join(c["source"]), f"{name}:{c['id']}", "exec")
    sim = json.loads((root / "simulation/simulation.ipynb").read_text())
    assert not any(c.get("id", "").startswith("ted-") and c["cell_type"] == "code" for c in sim["cells"])


@pytest.mark.parametrize("notebook_name", ["exploration", "analysis"])
@pytest.mark.parametrize("working_directory", [".", "empirical"])
def test_empirical_setup_resolves_same_paths(monkeypatch, notebook_name, working_directory):
    from types import SimpleNamespace

    root = NOTEBOOK.parents[1]
    monkeypatch.chdir(root / working_directory)
    nb = empirical_notebook(notebook_name)
    setup = next("".join(c["source"]) for c in nb["cells"] if c.get("id") == "setup")
    scope = {"get_ipython": lambda: SimpleNamespace(run_line_magic=lambda *args: None)}
    exec(compile(setup, "notebook-setup", "exec"), scope)
    assert scope["ROOT"] == root
    assert scope.get("DATA", scope.get("SAMPLE_DIR")) == root / "empirical/data"
    assert scope["OUT"] == scope["FIG"] == root / "empirical/output"


def test_composition_figure_is_generated_from_current_sample(tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda: None)
    selected = pd.DataFrame({"cpv3": ["336"] * 101 + ["331"] * 3,
                             "n1": [1] * 100 + [9, 0, 1, 1],
                             "n2": [1] * 101 + [2, 1, 1]})
    scope = dict(np=np, pd=pd, plt=plt, selected=selected, CPVS=["336", "331"], FIG=tmp_path)
    exec(compile(sources()["composition-figure"], "composition-figure", "exec"), scope)
    assert scope["composition_counts"].sum() == len(selected)
    assert scope["composition_counts"].loc[("336", 1, 1)] == 100
    assert (tmp_path / "composition_cells.png").stat().st_size > 0
    plt.close("all")

