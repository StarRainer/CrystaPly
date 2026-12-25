import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from training import GameConfig


class GameConfigTests(unittest.TestCase):
    def test_amazons(self):
        path = Path(__file__).resolve().parents[1] / "configs" / "amazons.toml"
        expected = GameConfig("amazons", 8, 8, ("move", "shoot"))
        self.assertEqual(GameConfig.load(path), expected)

    def test_ataxx(self):
        path = Path(__file__).resolve().parents[1] / "configs" / "ataxx.toml"
        self.assertEqual(GameConfig.load(path), GameConfig("ataxx", 7, 7, ("move",)))

    def test_malformed_game(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.toml"
            for text in (
                "",
                "game = 'unknown'",
                "[game]\nid = 'test'\nwidth = true\nheight = 3\nphases = ['place']",
                "[game]\nid = 'test'\nwidth = 3\nheight = 3\nphases = ['a', 'a']",
            ):
                with self.subTest(text=text), self.assertRaises(ValueError):
                    path.write_text(text, encoding="utf-8")
                    GameConfig.load(path)
