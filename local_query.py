def is_model_quota_error(error: Exception) -> bool:
    message = str(error)
    quota_markers = (
        "AllocationQuota.FreeTierOnly",
        "free tier",
        "insufficient_quota",
        "quota",
    )
    return any(marker.lower() in message.lower() for marker in quota_markers)


def local_query_fallback(question: str, user_ctx, execute_sql_func):
    line_id = _ctx_value(user_ctx, "line_id")
    sql = (
        "SELECT device_name, parameter, value, tolerance, last_updated "
        "FROM device_parameters "
        f"WHERE line_id = '{_escape_sql_literal(line_id)}'"
    )
    rows = execute_sql_func(sql, user_ctx)
    matched_rows = _match_parameter_rows(question, rows)

    if not matched_rows:
        return {
            "answer": "大模型服务暂时不可用，本地数据库中也没有匹配到当前问题的设备参数。",
            "source_data": [
                {
                    "tool": "local_device_parameters",
                    "query": sql,
                    "result": rows,
                }
            ],
        }

    return {
        "answer": _format_parameter_answer(matched_rows),
        "source_data": [
            {
                "tool": "local_device_parameters",
                "query": sql,
                "result": matched_rows,
            }
        ],
    }


def _ctx_value(user_ctx, key: str):
    if isinstance(user_ctx, dict):
        return user_ctx[key]
    return getattr(user_ctx, key)


def _escape_sql_literal(value) -> str:
    return str(value).replace("\\", "\\\\").replace("'", "''")


def _match_parameter_rows(question: str, rows):
    question = question or ""
    device_matches = [
        row for row in rows if _text_overlaps(question, str(row.get("device_name", "")))
    ]
    search_space = device_matches or list(rows)

    parameter_matches = [
        row for row in search_space if _text_overlaps(question, str(row.get("parameter", "")))
    ]
    return parameter_matches or device_matches


def _text_overlaps(question: str, value: str) -> bool:
    if not question or not value:
        return False
    if value in question or question in value:
        return True
    return any(token in question for token in _tokens(value))


def _tokens(value: str):
    normalized = value.strip()
    if len(normalized) <= 2:
        return [normalized]
    return {normalized[index : index + 2] for index in range(len(normalized) - 1)}


def _format_parameter_answer(rows) -> str:
    lines = []
    for row in rows:
        value = row.get("value")
        tolerance = row.get("tolerance") or ""
        updated = row.get("last_updated") or "未知"
        lines.append(
            f"{row.get('device_name')}的{row.get('parameter')}为 {value}{tolerance}，"
            f"最后更新时间：{updated}。"
        )
    return "大模型服务暂时不可用，已根据本地设备参数表查询到：\n" + "\n".join(lines)
