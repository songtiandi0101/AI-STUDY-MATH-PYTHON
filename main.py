import base64
import json
import re  # 【新增】用于正则替换清洗数据
import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from typing import TypedDict, List

# ===================== 配置区 =====================
DEEPSEEK_API_KEY = ""
DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
MODEL_NAME = "deepseek-flash"

PROMPT_QUESTION = """
识别图片中的高中数学题，全部数学表达式转为标准、KaTeX兼容的LaTeX：
- 行内公式（和文字并排、选择题选项）【必须且只能】使用 $...$，【严禁使用】 \\(...\\) 
- 单独一行的公式、定义、大题式子【必须且只能】使用 $$...$$，【严禁使用】 \\[...\\]
对数写法：$\\ln x$、$\\log_{2}x$、$\\log_{10}x$，不要写log(x,2)这种ascii格式
三角函数：$\\sin x,\\cos x,\\tan x$
幂函数：$y=x^\\alpha$
根式：$\\sqrt{x}$，分式：\\frac{a}{b}
禁止markdown、禁止```代码块，只输出严格JSON。

你需要判断该题的题型并提取选项，同时尝试提取或生成标准答案和解析：
{
  "question": "带LaTeX标记的题干文本（选择题剔除选项，只留主干）",
  "question_type": 1, 2, 3, 4, 5 (1单选, 2多选, 3填空, 4解答, 5判断),
  "has_image": true 或 false,
  "options": [{"label": "A", "content": "内容"}] (无选项返回[]),
  "answer": "标准答案（选择题直接填字母如A，填空题填结果，解答题填最终结论，必须有）",
  "analysis": "详细解析步骤（支持LaTeX，按步骤写，如果图片中没有解析请你自己生成一份标准的）"
}
"""

PROMPT_HINTS = """
你是高中数学老师。根据下面的题目，生成"分步提示"，用于学生做题时逐步展开查看。
要求：
- 生成 3~5 步提示，由浅入深
- 第1步只给方向/考点，不要透露具体解法
- 中间步骤逐步给出关键思路、公式、方法
- 最后一步可以接近答案，但不要直接给出最终结果
- 每一步 1~2 句话，数学表达式【必须且只能】用 KaTeX 行内格式 $...$，【严禁使用】 \\(...\\)
- 不要出现"第一步""第二步"字样，前端会自动编号
- 只输出严格 JSON 字符串数组，禁止 markdown、禁止代码块

题目：
{question}

选项：
{options}

输出格式示例：
["提示内容1", "提示内容2", "提示内容3"]
"""
# ===================================================

app = FastAPI(title="习题识别接口")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"],
                   allow_headers=["*"])


class GraphState(TypedDict):
    img_data_url: str
    question_text: str
    question_type: int
    options: list
    has_image: bool
    answer: str
    analysis: str
    hints: list


# 【新增】清洗格式的工具函数
def clean_latex_delimiters(text: str) -> str:
    if not text:
        return text
    # 将 \( 和 \) 替换为 $ $
    text = re.sub(r'\\\((.*?)\\\)', r'$\1$', text)
    # 将 \[ 和 \] 替换为 $$ $$
    text = re.sub(r'\\\[(.*?)\\\]', r'$$\1$$', text)
    return text


def recognize_question(state: GraphState):
    llm = ChatOpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL, model=MODEL_NAME, temperature=0.1)
    msg = HumanMessage(content=[
        {"type": "text", "text": PROMPT_QUESTION},
        {"type": "image_url", "image_url": {"url": state["img_data_url"]}}
    ])
    resp = llm.invoke([msg])
    try:
        content = resp.content.strip().replace("```json", "").replace("```", "")
        data = json.loads(content)

        # 清洗题干和选项
        q_text = clean_latex_delimiters(data.get("question", ""))
        options = data.get("options", [])
        for opt in options:
            opt['content'] = clean_latex_delimiters(opt.get('content', ''))

        return {
            "question_text": q_text,
            "question_type": data.get("question_type", 3),
            "options": options,
            "has_image": data.get("has_image", False),
            "answer": clean_latex_delimiters(data.get("answer", "")),
            "analysis": clean_latex_delimiters(data.get("analysis", ""))
        }
    except Exception as e:
        print("JSON解析失败:", e, resp.content)
        return {"question_text": resp.content, "question_type": 3, "options": [], "has_image": False, "answer": "",
                "analysis": ""}


def generate_hints(state: GraphState):
    if not state.get("question_text", "").strip():
        return {"hints": []}
    llm = ChatOpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL, model=MODEL_NAME, temperature=0.3)
    options_str = json.dumps(state.get("options", []), ensure_ascii=False)
    prompt = PROMPT_HINTS.format(question=state["question_text"], options=options_str)
    resp = llm.invoke([HumanMessage(content=prompt)])
    try:
        content = resp.content.strip().replace("```json", "").replace("```", "")
        hints = json.loads(content)
        if not isinstance(hints, list): hints = []
        # 清洗提示
        hints = [clean_latex_delimiters(str(h).strip()) for h in hints if str(h).strip()]
        return {"hints": hints}
    except Exception as e:
        print("思路解析失败:", e)
        return {"hints": []}


builder = StateGraph(GraphState)
builder.add_node("recognize_question", recognize_question)
builder.add_node("generate_hints", generate_hints)
builder.add_edge(START, "recognize_question")
builder.add_edge("recognize_question", "generate_hints")
builder.add_edge("generate_hints", END)
graph = builder.compile()


def crop_image_keep_only_graphics(img_bytes: bytes):
    try:
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None: return img_bytes
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
        row_sums = np.sum(thresh, axis=1)
        valid_rows = np.where(row_sums > 5)[0]
        if len(valid_rows) == 0: return img_bytes
        gaps = np.diff(valid_rows)
        max_gap_idx = np.argmax(gaps)
        if gaps[max_gap_idx] > 20:
            start_y = valid_rows[max_gap_idx + 1]
            end_y = min(valid_rows[-1] + 20, img.shape[0])
            cropped = img[start_y:end_y, :]
        else:
            cropped = img
        _, buffer = cv2.imencode('.png', cropped)
        return buffer.tobytes()
    except Exception as e:
        return img_bytes


@app.post("/recognize_only")
async def recognize_only(file: UploadFile = File(...)):
    img_bytes = await file.read()
    mime = file.content_type
    b64 = base64.b64encode(img_bytes).decode("utf-8")
    img_data_url = f"data:{mime};base64,{b64}"

    out = graph.invoke({
        "img_data_url": img_data_url, "question_text": "", "question_type": 3,
        "options": [], "has_image": False, "answer": "", "analysis": "", "hints": []
    })

    image_base64 = ""
    if out["has_image"]:
        cropped_bytes = crop_image_keep_only_graphics(img_bytes)
        b64_cropped = base64.b64encode(cropped_bytes).decode("utf-8")
        image_base64 = f"data:image/png;base64,{b64_cropped}"

    return {
        "code": 200, "msg": "识别完成",
        "data": {
            "question": out["question_text"],
            "question_type": out["question_type"],
            "options": out["options"],
            "has_image": out["has_image"],
            "image_base64": image_base64,
            "answer": out.get("answer", ""),
            "analysis": out.get("analysis", ""),
            "hints": out.get("hints", [])
        }
    }


class HintReq(BaseModel):
    question: str
    options: list = []


@app.post("/generate_hints_only")
async def generate_hints_only(req: HintReq):
    if not req.question.strip():
        return {"code": 400, "msg": "题干不能为空", "data": {"hints": []}}
    out = generate_hints({"question_text": req.question, "options": req.options})
    return {"code": 200, "msg": "ok", "data": {"hints": out["hints"]}}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000)