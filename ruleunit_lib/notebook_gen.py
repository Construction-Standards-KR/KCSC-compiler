import os
import textwrap
import nbformat
import time
from nbformat.v4 import new_notebook, new_code_cell
from .code_utils import appendix_tag, notebook_code, numeric_tokens, split_ruleunit_code

# Optional genai import
try:
    from google import genai
    from pydantic import BaseModel
    class CodeTitlePair(BaseModel):
        code: str
        title: str
except ImportError:
    genai = None

APPENDIX_PATTERN = r"\(부록(?P<number>\d*)\)"
ITEM_DISPLAY_INDEXES = [2, 3, 4, 5, 6]


def strip_appendix_label(value):
    import re

    return re.sub(APPENDIX_PATTERN, "", str(value))


def appendix_ref_prefix(ruleunit):
    import re

    match = re.search(APPENDIX_PATTERN, str(ruleunit))
    return match.group(0) if match else ""


def generate_ai_title(client, code, description, content):
    if genai is None:
        return "제목 없음"
    
    prompt = f"""해당 내용의 키워드(검토항목명)을 추천해주세요. 단, content : 내용 없음 일 경우 description에서 키워드를 추천해주세요.
description이 적용범위, 참고기준, 용어의 정의, 기호의 정의인 경우, 해당 키워드를 적용해주세요.
description : {description}
content : {content}"""

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_json_schema": CodeTitlePair.model_json_schema(),
            },
        )
        result = CodeTitlePair.model_validate_json(response.text)
        return result.title
    except Exception as e:
        if "RESOURCE_EXHAUSTED" in str(e):
            time.sleep(13)
            return generate_ai_title(client, code, description, content)
        return "제목 생성 실패"

def description_add(ruleunit, description, mapping_dict):
    codes = ruleunit.split("_")
    item_codes = codes[2:] 
    extras = []
    for idx, item in enumerate(item_codes):
        item = item.rstrip("Z")
        if item in mapping_dict and idx < len(ITEM_DISPLAY_INDEXES):
            display_idx = ITEM_DISPLAY_INDEXES[idx]
            if display_idx < len(mapping_dict[item]):
                extras.append(mapping_dict[item][display_idx])
    if not extras:
        return description
    return (str(description) + "\n" + "\n".join(extras)).strip()

def create_ruleunit_notebook(
    ruleunit, ref_code, ref_date, doc_date, description, title, standard_title, appendix, output_base_dir, type_str
):
    ruleunit_name = notebook_code(ruleunit)
    parsed_code = split_ruleunit_code(ruleunit)
    if appendix and (parsed_code is None or not parsed_code["appendix_tag"]):
        head, separator, tail = ruleunit_name.partition("_")
        ruleunit_name = head + separator + (appendix_tag(appendix) or "AA") + tail

    description_indented = textwrap.indent(str(description), '    ')
    nb = new_notebook()
    nb.cells = [
        new_code_cell("!git clone https://github.com/KU-HIAI/tomok.git"),
        new_code_cell("cd tomok"),
        new_code_cell(f'''import tomok\n\nclass {ruleunit_name}(tomok.RuleUnit):\n    priority = 1\n    acc_able = True\n    author = '국가건설기준센터'\n    ref_code = '{ref_code}'\n    ref_date = '{ref_date}'\n    doc_date = '{doc_date}'\n    title = '{title}'\n\n    description = """\n    {standard_title}\n{description_indented}\n    """\n\n    content = """\n    """'''),
        new_code_cell(f'''ruleunit = {ruleunit_name}()\n\nruleunit.verify()''')
    ]

    folder_path = os.path.join(output_base_dir, type_str, "Ruleunit")
    os.makedirs(folder_path, exist_ok=True)
    with open(os.path.join(folder_path, f"{ruleunit_name}.ipynb"), 'w', encoding='utf-8') as f:
        nbformat.write(nb, f)

def standard_code_parser(standard_list, mapping_dict, standard, appendix, standard_df):
    idx, section, indices = 0, "", ["", "", "", "", ""]
    rows = standard_df.loc[standard_df['standard'] == standard, 'name']
    title = rows.values[0] if not rows.empty else ""
    for item in standard_list:
        if idx == 0:
            chunks = [token.rstrip("Z") for token in (numeric_tokens(item) or ())]
            section = ".".join([mapping_dict[c][0] for c in chunks if c in mapping_dict])
            idx += 1
        elif 1 <= idx <= len(ITEM_DISPLAY_INDEXES) and item.rstrip("Z") in mapping_dict:
            item = item.rstrip("Z")
            display_idx = ITEM_DISPLAY_INDEXES[idx - 1]
            if display_idx < len(mapping_dict[item]):
                indices[idx-1] = mapping_dict[item][display_idx]
            idx += 1
    ref_code = f"{standard} {section} {' '.join(indices)}".strip()
    if appendix:
        prefix = appendix_ref_prefix(appendix) if isinstance(appendix, str) else "(부록)"
        ref_code = f"{prefix}{ref_code}"
    return ref_code, title
