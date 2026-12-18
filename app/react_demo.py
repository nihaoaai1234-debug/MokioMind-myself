import json
import re

# ============================================================
# 【1. 工具定义】
# 工具就是一个普通 Python 函数，输入参数，返回字符串结果。
# ============================================================

WEATHER_DB = {
    "北京": "晴，25°C",
    "上海": "小雨，22°C",
    "广州": "多云，28°C",
}


def get_weather(city: str) -> str:
    """假天气工具：查不到就返回未知城市。"""
    return WEATHER_DB.get(city, f"未知城市：{city}")


def calculator(expr: str) -> str:
    """假计算器工具：演示用，实际项目要做安全限制。"""
    try:
        # 仅演示，限制 builtins，避免执行危险代码
        result = eval(expr, {"__builtins__": {}}, {})
        return str(result)
    except Exception as e:
        return f"计算错误：{e}"


# 工具注册表：模型输出的 tool 名字 -> 真正执行的函数
TOOLS = {
    "get_weather": get_weather,
    "calculator": calculator,
}


# ============================================================
# 【2. 模拟 LLM 输出】
# 真实大模型会输出一段文本，我们这里用规则模拟：
# 第一轮输出 Thought + Action JSON；
# 看到历史里有 Observation 后，第二轮输出 Final Answer。
# ============================================================

def mock_llm(question: str, history: list[str]) -> str:
    # 如果历史里已经有 Observation，说明工具执行过了，可以给最终答案
    observations = [line for line in history if line.startswith("Observation:")]
    if observations:
        last_obs = observations[-1].replace("Observation:", "").strip()
        return f"Thought: 我已经拿到工具结果，可以回答用户了。\nFinal Answer: 根据工具结果：{last_obs}"

    # 第一轮：根据问题判断该调哪个工具
    if "天气" in question:
        city = "北京"
        for c in WEATHER_DB:
            if c in question:
                city = c
                break
        action = {"tool": "get_weather", "args": {"city": city}}
        return (
            "Thought: 用户问天气，我需要调用 get_weather 工具。\n"
            f"Action: {json.dumps(action, ensure_ascii=False)}"
        )

    if "计算" in question or "算" in question or re.search(r"\d", question):
        # 从问题里粗略提取算式，例如 "请计算 2+3*4"
        match = re.search(r"[\d\.\+\-\*/\(\)\s]+", question)
        expr = match.group(0).strip() if match else "1+1"
        action = {"tool": "calculator", "args": {"expr": expr}}
        return (
            "Thought: 用户需要计算，我调用 calculator 工具。\n"
            f"Action: {json.dumps(action, ensure_ascii=False)}"
        )

    return "Thought: 这个问题不需要工具。\nFinal Answer: 我现在只能演示天气查询和简单计算。"


# ============================================================
# 【3. 解析 Action JSON】
# 从模型输出文本里找到 Action: 后面的 JSON
# ============================================================

def parse_action(text: str):
    for line in text.splitlines():
        if line.startswith("Action:"):
            action_str = line[len("Action:"):].strip()
            try:
                return json.loads(action_str)
            except json.JSONDecodeError as e:
                print(f"Action JSON 解析失败：{e}")
                return None
    return None


# ============================================================
# 【4. ReAct 主循环】
# Thought -> Action -> Observation -> 拼回 history -> 下一轮
# 用 max_steps 防止死循环
# ============================================================

def run_react(question: str, max_steps: int = 5):
    history = [f"Question: {question}"]

    for step in range(1, max_steps + 1):
        print(f"\n========== Step {step} ==========")
        llm_output = mock_llm(question, history)
        print(llm_output)
        history.append(llm_output)

        # 如果模型给了 Final Answer，就结束
        if "Final Answer:" in llm_output:
            final_answer = llm_output.split("Final Answer:", 1)[1].strip()
            print("\n========== 最终结果 ==========")
            print(final_answer)
            return final_answer

        # 否则解析 Action
        action = parse_action(llm_output)
        if action is None:
            print("没有解析到 Action，终止。")
            return "解析 Action 失败"

        tool_name = action.get("tool")
        args = action.get("args", {})

        if tool_name not in TOOLS:
            print(f"未知工具：{tool_name}，终止。")
            return f"未知工具：{tool_name}"

        # 真正执行工具
        observation = TOOLS[tool_name](**args)
        obs_line = f"Observation: {observation}"
        print(obs_line)

        # 把 Observation 拼回上下文，下一轮模型能看到
        history.append(obs_line)

    print(f"\n达到最大步数 {max_steps}，仍未得到 Final Answer。")
    return "达到最大步数"


if __name__ == "__main__":
    print(">>> 测试 1：天气查询")
    run_react("北京今天天气怎么样？")

    print("\n\n>>> 测试 2：简单计算")
    run_react("请计算 2+3*4")