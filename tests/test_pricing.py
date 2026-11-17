"""Behavioral checks for the pricing and index pipeline."""

import unittest

import numpy as np
import pandas as pd

from trr.pricing import (
    fit_brand_indices,
    fit_price_prediction,
    prepare_pricing_data,
)


class PricingTests(unittest.TestCase):
    def make_sales(self) -> pd.DataFrame:
        rows = []
        for month in range(1, 7):
            for brand in ("gucci", "chanel"):
                for item in range(40):
                    price = (200 if brand == "gucci" else 400) * (1.08 ** (month - 1))
                    price *= 1.5 if item % 2 else 1
                    rows.append(
                        {
                            "date": pd.Timestamp(2026, month, item % 27 + 1),
                            "listing_id": f"{month}-{brand}-{item}",
                            "title": "Leather shoulder bag" if item % 2 else "Canvas tote bag",
                            "category_2": "handbags",
                            "subcategory": "shoulder-bags" if item % 2 else "totes",
                            "brand_slug": brand,
                            "price_usd": price,
                        }
                    )
        return pd.DataFrame(rows)

    def test_cleaning_deduplicates_and_removes_invalid_prices(self):
        frame = self.make_sales().iloc[:2].copy()
        extra = frame.assign(
            listing_id=["zero", "generic"],
            price_usd=[0, 100],
            brand_slug=["gucci", "ring"],
        )
        frame = pd.concat([frame, frame.iloc[[0]], extra])
        clean = prepare_pricing_data(frame)
        self.assertEqual(len(clean), 3)
        self.assertIn("unbranded", clean["brand_clean"].to_list())

    def test_future_holdout_and_index_direction(self):
        data = prepare_pricing_data(self.make_sales())
        _, predictions, metrics = fit_price_prediction(data, train_end=pd.Timestamp("2026-04-30"))
        self.assertTrue((predictions["date"] > pd.Timestamp("2026-04-30")).all())
        self.assertTrue(np.isfinite(predictions["predicted_usd"]).all())
        self.assertEqual(set(metrics["model"]), {"hedonic", "brand_category_median"})
        indices, _ = fit_brand_indices(data, ["gucci", "chanel"], base_month="2026-01")
        base = indices.loc[indices["month"].eq("2026-01"), "hedonic_index"]
        self.assertTrue(np.allclose(base, 100))
        self.assertTrue((indices.loc[indices["month"].eq("2026-06"), "hedonic_index"] > 100).all())


if __name__ == "__main__":
    unittest.main()
