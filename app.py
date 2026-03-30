"""
EthnoCoder —— 定性研究智能编码助手（Streamlit 网页版）

【运行前请安装依赖】在终端执行（建议复制整行）：

    pip install streamlit openai pandas "altair>=4.0,<5"

说明：旧版 Streamlit 依赖 Altair 绘图库；若您电脑上的 Altair 太新，可能出现
      “No module named 'altair.vegalite.v4'”，此时务必加上后面的 altair 版本约束。

【正确启动方式 —— 必须用 streamlit 命令】
在项目目录（含 app.py 的文件夹）下执行其一：

    py -m streamlit run app.py
    或
    streamlit run app.py

请不要用「python app.py」来开网页：那样不会正常启动 Streamlit 内置服务器，
终端里往往看不到访问地址，页面也可能打不开。

【终端里没看到网址时】
1. 向上滚动终端输出，地址一般在几行 “You can now view your Streamlit app” 附近。
2. 直接在浏览器地址栏输入（本机默认端口多为 8501）：

    http://localhost:8501

3. 若 8501 被占用，Streamlit 会自动改用 8502、8503……请以终端里显示的为准。

【关于 Python 3.9.7】
若 pip 提示无法安装较新的 Streamlit，可继续使用当前已安装的 Streamlit；
若遇依赖冲突，可尝试：pip install "altair>=4.0,<5"

说明：本应用从侧边栏读取您输入的 DeepSeek API Key，不会写入 .env 文件；
      密钥仅在本机当前会话中使用，请勿在公共电脑上使用。
"""

import io
import json

import pandas as pd
import streamlit as st
from openai import OpenAI

# ---------------------------------------------------------------------------
# Streamlit 规定：set_page_config 必须是本脚本里第一个 Streamlit 命令，
# 因此放在所有 st.title / st.sidebar 等调用之前。
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="EthnoCoder：定性研究智能编码助手",
    layout="wide",  # 宽屏布局，表格更易横向展开阅读
    initial_sidebar_state="expanded",  # 默认展开侧边栏，方便先填 API Key
)


# ===========================================================================
# 以下为「核心业务逻辑」：与命令行版保持一致 —— DeepSeek + 开放式编码 Prompt
# ===========================================================================


def build_system_prompt() -> str:
    """
    构造系统提示词（System Prompt）。

    作用：告诉大模型「你是谁、要做什么事、输出什么格式」。
    这里要求模型扮演严谨的社会学研究助手，对访谈稿做「开放式编码」，
    并且只返回一个合法的 JSON 对象（与 response_format=json_object 配套）。
    """
    return (
        "你将作为一名严谨的社会学定性研究助手，负责对访谈文本进行「开放式编码」（Open Coding）。\n"
        "任务要求：\n"
        "1. 仔细阅读用户提供的完整访谈文本。\n"
        "2. 将文本拆分为若干意义单元（Meaning Unit），对每个单元给出开放式编码结果。\n"
        "3. 你必须只输出一个 JSON 对象，不要输出任何 Markdown 代码块、说明文字或多余字符。\n"
        "4. JSON 结构必须严格如下：\n"
        '   - 顶层是一个对象，且必须包含键 "data"。\n'
        '   - "data" 的值是一个数组；数组中每个元素是一个对象，且必须包含且仅使用以下四个字符串字段：\n'
        '     "Meaning_Unit"：意义单元的简要概括（原文缩写，约 15～40 字）。\n'
        '     "Open_Code"：对该意义单元的抽象开放式概念标签。\n'
        '     "Emotion"：情感极性，例如「积极」「中性」「消极」。\n'
        '     "Rationale"：一句话（约 30 字以内）说明编码理由。\n'
        "示例结构："
        '{"data":[{"Meaning_Unit":"...","Open_Code":"...","Emotion":"...","Rationale":"..."}]}\n'
    )


def run_deepseek_open_coding(api_key: str, interview_text: str) -> pd.DataFrame:
    """
    调用 DeepSeek API，完成开放式编码，并返回整理好的 DataFrame。

    参数:
        api_key: DeepSeek 的 API 密钥（来自侧边栏密码框，不在代码里写死）。
        interview_text: 访谈全文（UTF-8 字符串）。

    返回:
        包含四列（Meaning_Unit, Open_Code, Emotion, Rationale）的 pandas.DataFrame。

    说明:
        - 使用 OpenAI 官方 Python 库，通过 base_url 指向 DeepSeek，与官方文档一致。
        - response_format 设为 json_object，约束模型只输出 JSON，便于程序解析。
    """
    # 去掉首尾空格，避免用户复制密钥时带入换行
    key = api_key.strip()
    if not key:
        raise ValueError("API Key 不能为空。")

    # 初始化客户端：api_key 与 base_url 按 DeepSeek 文档配置
    # timeout：秒；避免网络异常时长时间无响应（可按需调大）
    client = OpenAI(
        api_key=key,
        base_url="https://api.deepseek.com",
        timeout=120.0,
    )

    system_prompt = build_system_prompt()

    # Chat Completions：一条系统消息 + 一条用户消息（访谈正文）
    completion = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": interview_text},
        ],
        # 强制返回「一个 JSON 对象」；与 Prompt 中的 {"data":[...]} 结构一致
        response_format={"type": "json_object"},
    )

    raw_content = completion.choices[0].message.content
    if raw_content is None:
        raise ValueError("模型返回内容为空，无法解析 JSON。")

    # ---------- 解析 JSON：取出 data 列表 ----------
    try:
        payload = json.loads(raw_content)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"模型返回的不是合法 JSON。原始内容：\n{raw_content}\n错误：{e}"
        ) from e

    if not isinstance(payload, dict):
        raise ValueError('模型返回的 JSON 根节点必须是对象，且应包含 "data" 键。')
    if "data" not in payload:
        raise ValueError('模型返回的 JSON 中缺少 "data" 键。')
    rows = payload["data"]
    if not isinstance(rows, list):
        raise ValueError('"data" 的值必须是一个数组（列表）。')

    # 统一列名与顺序，方便表格展示与导出 CSV
    expected_cols = ["Meaning_Unit", "Open_Code", "Emotion", "Rationale"]
    df = pd.DataFrame(rows)
    for col in expected_cols:
        if col not in df.columns:
            df[col] = None
    df = df[expected_cols]
    return df


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """
    将 DataFrame 转为带 BOM 的 UTF-8 字节串，便于 Excel 正确打开中文列名。

    说明：utf-8-sig 会在文件开头加入 BOM，Windows 下 Excel 双击打开时较少乱码。
    """
    buffer = io.BytesIO()
    df.to_csv(buffer, index=False, encoding="utf-8-sig")
    return buffer.getvalue()


# ===========================================================================
# 页面主体：布局、侧边栏、上传、按钮、结果展示与下载
# ===========================================================================


def main():
    """渲染整页 Streamlit 界面，并处理用户交互。"""

    # ---------- 页面大标题与项目简介 ----------
    st.title("💡 EthnoCoder 智能编码助手")
    st.markdown(
        """
**EthnoCoder** 面向质性研究中的「开放式编码」环节：您上传访谈稿（.txt），
由大模型协助拆分为意义单元，并给出概念标签、情感极性与简要学理说明。
结果以表格呈现，并可一键下载为 `codebook.csv`，便于在 NVivo、Excel 或论文中继续整理。

---
"""
    )

    # ---------- 左侧边栏：API Key（密码形式，显示为星号）----------
    st.sidebar.header("连接设置")
    st.sidebar.markdown(
        "在下方输入您的 **DeepSeek API Key**。"
        "密钥仅用于本次会话请求，不会保存到项目文件。"
    )
    # type="password"：输入内容以掩码显示，避免旁人窥屏
    api_key_input = st.sidebar.text_input(
        label="DeepSeek API Key",
        type="password",
        placeholder="在此粘贴 sk- 开头的密钥",
        help="来自 DeepSeek 开放平台；请勿分享给他人。",
    )

    # ---------- 主区域：上传访谈稿（仅限 .txt）----------
    st.subheader("1. 上传访谈文本")
    uploaded = st.file_uploader(
        label="选择 .txt 格式的访谈稿",
        type=["txt"],  # 只允许扩展名为 txt 的文件，减少误传 Word/PDF
        help="请先将访谈记录保存为 UTF-8 编码的纯文本文件再上传。",
    )

    # 若用户已选择文件，则按 UTF-8 解码为 Python 字符串（即「文本」）
    interview_text = None
    if uploaded is not None:
        try:
            # getvalue() 得到字节串；decode("utf-8") 得到 str
            interview_text = uploaded.getvalue().decode("utf-8")
        except UnicodeDecodeError:
            st.error(
                "该文件无法按 **UTF-8** 解码。请用记事本、VS Code 等将访谈稿「另存为」UTF-8 编码的 .txt 后再试。"
            )
            interview_text = None

    # ---------- 判断是否具备「开始编码」的条件 ----------
    has_key = bool(api_key_input and api_key_input.strip())
    has_file = uploaded is not None and interview_text is not None
    can_run = has_key and has_file

    if not has_key:
        st.sidebar.caption("请先填写 API Key。")
    if not has_file:
        st.info("请先上传 `.txt` 访谈稿。")
    elif interview_text is not None and len(interview_text.strip()) == 0:
        st.warning("上传的文件内容为空，请检查文件后重新上传。")
        can_run = False

    st.subheader("2. 开始分析")
    # 主按钮：Streamlit 1.12 等旧版不支持 use_container_width（按钮全宽），故不传入该参数。
    # 新版支持 disabled 时，条件未满足则灰色不可点；旧版无 disabled 时，点后会用下方 warning 提示。
    # 说明：你的环境是 Streamlit 1.12，st.button 不支持 type/disabled 参数。
    # 因此我们改为：按钮始终可点，但在点击后用 can_run 控制是否真正调用 API。
    start_clicked = st.button(
        "开始智能编码",
        help="需同时填写 API Key 并上传非空 txt 文件；若不满足会提示你先补齐。",
    )

    # ---------- 点击按钮后：Spinner + 调用 API + 展示结果 ----------
    # 仅当用户点击，且（密钥 + 文件）齐全时才真正请求 API，避免误消耗额度
    if start_clicked and not can_run:
        st.warning("请先填写侧边栏的 **DeepSeek API Key**，并上传内容非空的 **.txt** 访谈稿。")

    if start_clicked and can_run:
        with st.spinner("🧠 正在深度阅读访谈记录，请稍候..."):
            try:
                result_df = run_deepseek_open_coding(api_key_input, interview_text)
            except Exception as e:
                st.error(f"调用失败：{e}")
                st.stop()

        st.success(f"分析完成，共生成 **{len(result_df)}** 条编码记录。")

        st.subheader("3. 编码结果")
        # 新版 Streamlit 支持 column_config / hide_index；1.12 等旧版不支持，故分层回退。
        _h = min(600, 50 + len(result_df) * 36)
        try:
            st.dataframe(
                result_df,
                height=_h,
                column_config={
                    "Meaning_Unit": st.column_config.TextColumn(
                        "意义单元", width="large"
                    ),
                    "Open_Code": st.column_config.TextColumn(
                        "开放式编码", width="medium"
                    ),
                    "Emotion": st.column_config.TextColumn("情感", width="small"),
                    "Rationale": st.column_config.TextColumn(
                        "编码理由", width="large"
                    ),
                },
                hide_index=True,
            )
        except (TypeError, AttributeError):
            try:
                st.dataframe(result_df, height=_h)
            except TypeError:
                st.dataframe(result_df)

        csv_bytes = dataframe_to_csv_bytes(result_df)
        # 旧版 Streamlit 的 download_button 同样不支持 use_container_width，故省略。
        try:
            st.download_button(
                label="下载 codebook.csv",
                data=csv_bytes,
                file_name="codebook.csv",
                mime="text/csv",
                help="将当前表格以 CSV 格式保存到本机，可用 Excel 打开。",
            )
        except TypeError:
            st.download_button(
                label="下载 codebook.csv",
                data=csv_bytes,
                file_name="codebook.csv",
                mime="text/csv",
                help="将当前表格以 CSV 格式保存到本机，可用 Excel 打开。",
            )


if __name__ == "__main__":
    main()
