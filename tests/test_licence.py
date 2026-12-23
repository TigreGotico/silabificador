"""The installed package carries the notice of the Infopédia data."""
from importlib.metadata import metadata
from importlib.resources import files


def test_the_metadata_names_the_code_and_data_licences():
    expression = metadata("silabificador")["License-Expression"] or ""
    assert set(expression.split(" AND ")) == {"MIT", "CC-BY-NC-SA-4.0"}


def test_the_package_ships_the_infopedia_notice():
    assert "silabificador/data/LICENSE.infopedia" in (metadata("silabificador").get_all("License-File") or [])
    notice = files("silabificador").joinpath("data", "LICENSE.infopedia").read_text(encoding="utf-8")
    text = " ".join(notice.split())
    assert "Porto Editora holds the rights to the dictionary and gave no licence" in text
    assert "https://creativecommons.org/licenses/by-nc-sa/4.0/" in text
    assert "The label gives no permission from Porto Editora." in text
