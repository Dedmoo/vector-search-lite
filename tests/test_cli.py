from vector_search_lite.cli import main


def test_cli_search(capsys):
    code = main(
        [
            "machine learning",
            "-d",
            "d1=Machine learning models need data",
            "-d",
            "d2=Olive oil and vegetables",
            "-k",
            "1",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "d1" in out
