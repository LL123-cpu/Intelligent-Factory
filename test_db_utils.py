import unittest

from sqlalchemy.engine import make_url

from db_utils import build_mysql_uri


class BuildMysqlUriTest(unittest.TestCase):
    def test_uses_pymysql_driver_and_utf8mb4_charset(self):
        config = {
            "host": "127.0.0.1",
            "port": 3306,
            "user": "root",
            "password": "pass word",
            "database": "factory_kb1",
            "charset": "utf8mb4",
        }

        uri = build_mysql_uri(config)
        url = make_url(uri)

        self.assertEqual(url.drivername, "mysql+pymysql")
        self.assertEqual(url.username, "root")
        self.assertEqual(url.password, "pass word")
        self.assertEqual(url.host, "127.0.0.1")
        self.assertEqual(url.port, 3306)
        self.assertEqual(url.database, "factory_kb1")
        self.assertEqual(url.query["charset"], "utf8mb4")


if __name__ == "__main__":
    unittest.main()
