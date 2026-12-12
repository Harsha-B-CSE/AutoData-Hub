"""Tab 4 must tolerate raw datasets that already contain anomaly columns."""

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().parents[1] / "app.py"


@pytest.mark.parametrize(
    ("csv", "expected_columns"),
    [
        (
            b"id,anomaly_flag,value\n1,0,10\n2,1,99\n3,1,42\n",
            ["anomaly_flag", "id", "value"],
        ),
        (
            b"id,anomaly_flag,anomaly_score_ensemble,value\n1,0,0.1,10\n2,1,0.9,99\n3,1,0.5,42\n",
            ["anomaly_flag", "anomaly_score_ensemble", "id", "value"],
        ),
        (
            b"id,anomaly_flag,anomaly_score_ensemble,anomaly_vote_count,value\n"
            b"1,0,0.1,0,10\n2,1,0.9,3,99\n3,1,0.5,2,42\n",
            ["anomaly_flag", "anomaly_score_ensemble", "anomaly_vote_count", "id", "value"],
        ),
    ],
)
def test_preexisting_anomaly_columns_render_without_missing_column_keyerror(csv, expected_columns):
    app = AppTest.from_file(APP, default_timeout=60).run()
    app.file_uploader(key="file_uploader_tabular").upload("anomaly-flags.csv", csv, "text/csv").run()

    assert not app.exception, [error.value for error in app.exception]
    assert not app.error
    assert "v0_raw" in app.session_state["dataset_versions"]

    anomaly_tables = [
        element.value
        for element in app.dataframe
        if isinstance(element.value, pd.DataFrame) and "anomaly_flag" in element.value.columns
    ]
    assert anomaly_tables, "The flagged anomaly table did not render."
    table = anomaly_tables[-1]
    assert list(table.columns) == expected_columns
    assert table["anomaly_flag"].tolist() == [1, 1]
    if "anomaly_score_ensemble" in table.columns:
        assert table["anomaly_score_ensemble"].tolist() == [0.9, 0.5]
