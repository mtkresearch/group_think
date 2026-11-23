import re
import ast


def fix_unquoted_value(match):
    key, value = match.groups()
    value = value.strip()
    if not (value.startswith("'") or value.startswith('"')):
        value = f"'{value}'"
    return f"{key}: {value}"


def parse_llm_output(text):
    role_dict = {}
    dict_pattern = re.compile(r"{.*?}")
    matches = dict_pattern.findall(text)
    for match in matches:
        # Fix unquoted values for both 'role' and 'content'
        fixed = re.sub(r"('role'|'content')\s*:\s*([^,}]+)", fix_unquoted_value, match)
        try:
            d = ast.literal_eval(fixed)
            if isinstance(d, dict) and "role" in d and "content" in d:
                role_dict[d["role"]] = d  # Keep only the last occurrence
        except Exception:
            continue  # Skip malformed dicts
    return list(role_dict.values())
