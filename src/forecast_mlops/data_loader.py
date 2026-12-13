"""Load forecasting data from the source named in the config file."""

import tomllib
from pathlib import Path


def _load_m5():
    raise NotImplementedError("The M5 data source is not implemented yet.")


def _load_remote():
    raise NotImplementedError("The remote data source is not implemented yet.")


SOURCES = {
    "m5": _load_m5,
    "remote": _load_remote,
}


def load_data(config_path: Path = Path("config.toml")):
    """Load data from the source selected by ``[data] source`` in the config."""
    config = tomllib.loads(config_path.read_text())
    source = config["data"]["source"]
    if source not in SOURCES:
        raise ValueError(
            f"Unknown data source {source!r}. Choose from: {list(SOURCES)}"
        )
    return SOURCES[source]()
