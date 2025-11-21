import os
import re


def read_schema(schema_path):
    """
    读取 .schema 文件，直接返回整段文本。
    """
    with open(schema_path, "r") as f:
        return f.read()


def extract_sql_query(response):
    if response is None:
        return ""

    text = response.strip()

    if "SQL:" in text:
        text = text.split("SQL:", 1)[1].strip()

    text = text.replace("```sql", "").replace("```", "").strip()

    m = re.search(r"select\s", text, flags=re.IGNORECASE)
    if m:
        text = text[m.start():].strip()

    if ";" in text:
        before_semi = text.split(";", 1)[0]
        text = before_semi.strip() + ";"

    return text.strip()



def save_logs(output_path, sql_em, record_em, record_f1, error_msgs):
    """
    把结果简单写到一个 log 文件里。
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        f.write(f"SQL EM: {sql_em}\n")
        f.write(f"Record EM: {record_em}\n")
        f.write(f"Record F1: {record_f1}\n")
        f.write(f"Model Error Messages: {error_msgs}\n")
