"""The installed package carries the notice of the Infopédia data."""
from importlib.metadata import distribution


def test_the_metadata_names_the_code_and_data_licences():
    expression = distribution("silabificador").metadata["License-Expression"] or ""
    assert set(expression.split(" AND ")) == {"MIT", "CC-BY-NC-SA-4.0"}


def test_the_package_ships_the_infopedia_notice():
    [notice] = [f for f in distribution("silabificador").files
                if f.as_posix().endswith(".dist-info/licenses/silabificador/data/LICENSE.infopedia")]
    text = " ".join(notice.read_text(encoding="utf-8").split())
    assert "Porto Editora holds the rights to the dictionary and gave no licence" in text
    assert "https://creativecommons.org/licenses/by-nc-sa/4.0/" in text
    assert "The label gives no permission from Porto Editora." in text
