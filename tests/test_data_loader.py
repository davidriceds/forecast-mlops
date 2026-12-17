import pytest

from forecast_mlops.data_loader import SOURCES, load_data


def write_config(tmp_path, source):
    path = tmp_path / "config.toml"
    path.write_text(f'[data]\nsource = "{source}"\n')
    return path


@pytest.mark.parametrize("source", ["m5", "remote"])
def test_config_selects_source(tmp_path, monkeypatch, source):
    monkeypatch.setitem(SOURCES, source, lambda settings: f"{source} data")
    assert load_data(write_config(tmp_path, source)) == f"{source} data"


def test_unknown_source_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Unknown data source"):
        load_data(write_config(tmp_path, "typo"))


def test_remote_source_is_a_stub(tmp_path):
    with pytest.raises(NotImplementedError):
        load_data(write_config(tmp_path, "remote"))
