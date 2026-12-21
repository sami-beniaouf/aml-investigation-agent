from importlib.metadata import version

import aml_agent


def test_package_version_matches_metadata():
    assert aml_agent.__version__ == version("aml-agent")
