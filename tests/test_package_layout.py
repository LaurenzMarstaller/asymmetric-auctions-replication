from heterogeneous_auctions.paths import VIEWER_TEMPLATE_PATH


def test_viewer_template_exists() -> None:
    assert VIEWER_TEMPLATE_PATH.exists()
