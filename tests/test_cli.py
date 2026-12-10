from kmeans_bigdata.cli import main


def test_cli(tmp_path, capsys):
    chemin = str(tmp_path / "points.csv")
    assert main(["generer", chemin]) == 0
    assert main(["sequentiel", chemin, "-o", str(tmp_path / "res.csv")]) == 0
    assert main(["streaming"]) == 0
    sortie = capsys.readouterr().out
    assert "200 points" in sortie and "centre" in sortie and "ARI moyen" in sortie
