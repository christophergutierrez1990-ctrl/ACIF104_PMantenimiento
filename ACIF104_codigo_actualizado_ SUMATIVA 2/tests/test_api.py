"""Pruebas de integración contra los artefactos residuales publicados."""
import unittest
from fastapi.testclient import TestClient
from app.main import app, load_model


class RecommendationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.catalog = cls.client.get("/categories").json()
        cls.order = {key: values[0] for key, values in cls.catalog.items()}
        cls.order["anio"] = 2018

    def test_health_and_catalog(self):
        self.assertTrue(self.client.get("/health").json()["model_ready"])
        self.assertEqual(self.catalog, load_model().categories)
        self.assertEqual(set(self.catalog), {"region", "familia", "actividad", "criticidad", "mantenimiento"})
        self.assertEqual([len(self.catalog[key]) for key in ("region", "familia", "actividad", "criticidad", "mantenimiento")], [16, 5, 15, 4, 2])

    def test_valid_order(self):
        response = self.client.post("/predict", json=self.order)
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["modelo"], "Residual")
        scores = [item["probabilidad"] for item in result["top3"]]
        self.assertEqual(len(scores), 3)
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(all(0 <= score <= 1 for score in scores))
        self.assertEqual(len({item["proveedor"] for item in result["top3"]}), 3)
        self.assertEqual(len(result["explicacion_aproximada"]), 6)
        reconstructed = result["probabilidad_referencia"] + sum(
            item["cambio_probabilidad"] for item in result["explicacion_aproximada"]
        )
        self.assertAlmostEqual(reconstructed, scores[0], places=5)

    def test_unknown_categories_rejected(self):
        for key in self.catalog:
            with self.subTest(key=key):
                response = self.client.post("/predict", json={**self.order, key: "__inexistente__"})
                self.assertEqual(response.status_code, 422)
                self.assertEqual(response.json()["detail"]["campos"][0]["campo"], key)

    def test_invalid_year(self):
        for year in (1899, 2101, "2018", 2018.5):
            with self.subTest(year=year):
                self.assertEqual(self.client.post("/predict", json={**self.order, "anio": year}).status_code, 422)

    def test_missing_and_extra_fields(self):
        incomplete = dict(self.order)
        incomplete.pop("region")
        self.assertEqual(self.client.post("/predict", json=incomplete).status_code, 422)
        self.assertEqual(self.client.post("/predict", json={**self.order, "extra": True}).status_code, 422)

    def test_frontend(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.text.count("<select "), 5)
        self.assertIn("fetch('/categories')", response.text)


if __name__ == "__main__":
    unittest.main()
