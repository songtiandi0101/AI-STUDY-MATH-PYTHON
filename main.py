import base64
import json
import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from typing import TypedDict, List

# ===================== 配置区 =====================
DEEPSEEK_API_KEY = ""
DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
MODEL_NAME = "deepseek-flash"

# 【核心修改】：增加题型判断与选项提取逻辑
PROMPT_QUESTION = """
识别图片中的高中数学题，全部数学表达式转为标准、KaTeX兼容的LaTeX：
- 行内公式（和文字并排、选择题选项）使用 $...$ 
- 单独一行的公式、定义、大题式子用 $$...$$
对数写法：$\ln x$、$\log_{2}x$、$\log_{10}x$，不要写log(x,2)这种ascii格式
三角函数：$\sin x,\cos x,\tan x$
幂函数：$y=x^\alpha$
根式：$\sqrt{x}$，分式：\\frac{a}{b}
禁止markdown、禁止```代码块，只输出严格JSON。

你需要判断该题的题型（单选、多选、填空等）并提取选项：
{
  "question": "带LaTeX标记的题干文本（如果是选择题，请剔除A、B、C、D选项内容，只留主干问题）",
  "question_type": 1, 2, 3, 4, 5 (对应: 1单选, 2多选, 3填空, 4解答, 5判断),
  "has_image": true 或 false,
  "options": [
    {"label": "A", "content": "带LaTeX的选项内容"},
    {"label": "B", "content": "带LaTeX的选项内容"}
  ] (如果没有选项，请返回空数组 [])
}
"""
# ===================================================

app = FastAPI(title="习题识别接口")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class GraphState(TypedDict):
    img_data_url: str
    question_text: str
    question_type: int
    options: list
    has_image: bool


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
        return {
            "question_text": data.get("question", ""),
            "question_type": data.get("question_type", 3),
            "options": data.get("options", []),
            "has_image": data.get("has_image", False)
        }
    except Exception as e:
        print("JSON解析失败:", e, resp.content)
        # 兜底默认返回填空题
        return {"question_text": resp.content, "question_type": 3, "options": [], "has_image": False}


builder = StateGraph(GraphState)
builder.add_node("recognize_question", recognize_question)
builder.add_edge(START, "recognize_question")
builder.add_edge("recognize_question", END)
graph = builder.compile()


# ==================== 智能图像裁剪核心逻辑 ====================
def crop_image_keep_only_graphics(img_bytes: bytes):
    try:
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return img_bytes

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
        row_sums = np.sum(thresh, axis=1)
        valid_rows = np.where(row_sums > 5)[0]

        if len(valid_rows) == 0:
            return img_bytes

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
        print("图片裁剪失败:", e)
        return img_bytes


# ==================== 接口定义 ====================
@app.post("/recognize_only")
async def recognize_only(file: UploadFile = File(...)):
    img_bytes = await file.read()
    mime = file.content_type

    b64 = base64.b64encode(img_bytes).decode("utf-8")
    img_data_url = f"data:{mime};base64,{b64}"

    # 跑大模型链路
    out = graph.invoke({
        "img_data_url": img_data_url,
        "question_text": "",
        "question_type": 3,
        "options": [],
        "has_image": False
    })

    image_base64 = ""
    if out["has_image"]:
        cropped_bytes = crop_image_keep_only_graphics(img_bytes)
        b64_cropped = base64.b64encode(cropped_bytes).decode("utf-8")
        image_base64 = f"data:image/png;base64,{b64_cropped}"

    return {
        "code": 200,
        "msg": "识别完成",
        "data": {
            "question": out["question_text"],
            "question_type": out["question_type"],
            "options": out["options"],
            "has_image": out["has_image"],
            "image_base64": image_base64
        }
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000)