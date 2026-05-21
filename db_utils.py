from sqlalchemy.engine import URL


def build_mysql_uri(config: dict) -> str:
    return URL.create(
        "mysql+pymysql",
        username=config["user"],
        password=config["password"],
        host=config["host"],
        port=config["port"],
        database=config["database"],
        query={"charset": config.get("charset", "utf8mb4")},
    ).render_as_string(hide_password=False)
