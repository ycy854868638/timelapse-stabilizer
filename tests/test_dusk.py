"""Sparse, dim city lights below the horizon are not a star field."""
import unittest
import numpy as np
from scripts import scene_grade as sg


class DuskTests(unittest.TestCase):
    def test_distant_city_and_star_field(self):
        sky = np.full((360, 640, 3), 30, dtype=np.uint8)
        sky[150:194:12, 8:620:22] = 86
        night = sky.copy()
        night[200:350:10, 8:620:12] = [55, 93, 121]
        points = np.stack([sg.features(frame) for frame in (sky, sky, night, night)])
        self.assertEqual(sg.classify(points)["selected"], "city")
        self.assertEqual(sg.classify(points, "stars")["selected"], "stars")
        self.assertEqual(sg.classify(points[:2])["selected"], "stars")
        # One passing foreground light or a bright star field cannot decide a city.
        self.assertNotEqual(sg.classify(points[:3])["selected"], "city")
        night[:120:9, ::10] = 175
        self.assertEqual(sg.classify(np.stack([sg.features(night)]*4))["selected"], "stars")
