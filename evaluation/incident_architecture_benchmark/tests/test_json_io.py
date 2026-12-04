import unittest

from architecture_study.json_io import loads


class JsonTests(unittest.TestCase):
    def test_duplicate_and_nonfinite_are_rejected(self) -> None:
        for value in ('{"a":1,"a":2}', '{"n":NaN}', '{"n":Infinity}'):
            with self.assertRaises(ValueError):
                loads(value)


if __name__ == "__main__":
    unittest.main()
