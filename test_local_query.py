import unittest
from types import SimpleNamespace

from local_query import is_model_quota_error, local_query_fallback


class LocalQueryFallbackTest(unittest.TestCase):
    def test_detects_dashscope_free_tier_quota_errors(self):
        error = Exception(
            "Error code: 400 - {'code': 'AllocationQuota.FreeTierOnly'}"
        )

        self.assertTrue(is_model_quota_error(error))

    def test_answers_equipment_temperature_from_local_rows(self):
        ctx = SimpleNamespace(line_id="line_a1")
        rows = [
            {
                "device_name": "激光焊接机",
                "parameter": "焊接温度",
                "value": 385.5,
                "tolerance": "±2°C",
                "last_updated": "2025-10-17T10:08:54",
            },
            {
                "device_name": "电解液注入机",
                "parameter": "注液压力",
                "value": 2.35,
                "tolerance": "±0.05MPa",
                "last_updated": "2025-10-17T10:08:54",
            },
        ]

        def fake_execute_sql(sql, user_ctx):
            self.assertIn("device_parameters", sql)
            self.assertIs(user_ctx, ctx)
            return rows

        result = local_query_fallback("激光焊接机的温度", ctx, fake_execute_sql)

        self.assertIn("激光焊接机", result["answer"])
        self.assertIn("焊接温度", result["answer"])
        self.assertIn("385.5", result["answer"])
        self.assertEqual(result["source_data"][0]["tool"], "local_device_parameters")
        self.assertEqual(result["source_data"][0]["result"], [rows[0]])


if __name__ == "__main__":
    unittest.main()
