import re
import json
from copy import deepcopy

def parse_response(text):
    """
    在Prompt(非FC)模式下, 从模型原始输出文本中解析出(reasoning_content, tool_calls, content)
    """
    parse_success = True  # ✅ 默认成功，只有结构错误才 False
    result = {"reasoning_content": None, "tool_calls": None, "content": None}
    text = text.strip()

    # ====== 1. 匹配 think 段 ======
    # 要求 <think>...</think> 必须完整，否则 parse_fail
    think_match = re.search(
        r'(?:<|@)think(?:>|@)\s*(.*?)(?:<|@)/think(?:>|@)',
        text,
        re.DOTALL | re.IGNORECASE,
    )

    if think_match:
        result["reasoning_content"] = think_match.group(1).strip()
    elif re.search(r'(?:<|@)think(?:>|@)', text, re.IGNORECASE):
        # 说明存在开头 <think> 但没闭合
        parse_success = False
        result["reasoning_content"] = {"error": "Missing </think> or malformed think block"}

    # ====== 2. 匹配 tool_call 段 ======
    tool_calls = list(re.finditer(r'<tool_call>\s*(\{.*?\})\s*</tool_call>', text, re.DOTALL))
    tool_call_content = None

    if tool_calls:
        if len(tool_calls) > 1:
            print("Multiple <tool_call> found, using the first one.")
        tool_call_match = tool_calls[0]
        tool_call_content = tool_call_match.group(1)
    else:
        # ❗ 检查是否存在未闭合的 tool_call（例如只有 <tool_call> 没有 </tool_call>）
        if "<tool_call>" in text and "</tool_call>" not in text:
            parse_success = False
            result["tool_calls"] = [{"error": "Unclosed <tool_call> tag"}]

    # ====== 3. 提取 content ======
    if think_match and tool_call_content:
        # think 和 tool_call 都存在 → 中间内容
        think_end = think_match.end()
        tool_start = tool_call_match.start()
        result["content"] = text[think_end:tool_start].strip()
    elif think_match and not tool_call_content:
        # 只有 think → think 后的内容
        think_end = think_match.end()
        result["content"] = text[think_end:].strip()
    elif not think_match and tool_call_content:
        # 只有 tool_call → tool_call 前的内容
        tool_start = tool_call_match.start()
        result["content"] = text[:tool_start].strip()
    else:
        # 都没有 → 整个文本就是内容
        result["content"] = text.strip()

    # ====== 4. 解析 tool_call JSON ======
    if tool_call_content:
        try:
            tool_call_dict = json.loads(tool_call_content)
            # 检查字段
            required_fields = ["name", "arguments"]
            missing = [f for f in required_fields if f not in tool_call_dict]
            if missing:
                parse_success = False  # ❌ JSON结构错误
                result["tool_calls"] = [{
                    "error": f"Missing required field(s): {missing}",
                    "raw": tool_call_dict,
                }]
            else:
                result["tool_calls"] = [{"function": tool_call_dict}]
        except json.JSONDecodeError as e:
            parse_success = False  # ❌ JSON解析错误
            result["tool_calls"] = [{
                "error": f"Failed to parse tool_call JSON: {e}",
                "raw": tool_call_content,
            }]

    return parse_success, result


def parse_action(struct_response: dict):
    """解析struct_response 为 action"""
    try:
        # 情况 1: 只有工具调用，没有文本内容
        if not struct_response.get("content") and struct_response.get("tool_calls"):
            action = deepcopy(struct_response["tool_calls"][0]['function'])
            if isinstance(action['arguments'], str):
                action['arguments'] = json.loads(action['arguments'])

        # 情况 2: 只有文本内容，没有工具调用
        elif struct_response.get("content") and not struct_response.get("tool_calls"):
            action = {
                "name": "chat_with_user",
                "arguments": {"content": struct_response.get("content")}
            }

        # Case 3: Both text content and tool calls → ignore text content
        elif struct_response.get("content") and struct_response.get("tool_calls"):
            action = deepcopy(struct_response["tool_calls"][0]['function'])
            if isinstance(action['arguments'], str):
                action['arguments'] = json.loads(action['arguments'])

        # Case 4: Both are empty → error
        else:
            print("[parse_action] 无有效内容:", struct_response)
            return False, {}

        return True, action

    except Exception as e:
        print(f"[parse_action] 解析异常: {e}, 原始数据: {struct_response}")
        return False, {}




if __name__ == "__main__":
    text = """
    <think>
    我需要调用天气工具来获取信息。
    </think>
    请稍等，我来查询天气数据。
    <tool_call>{"name": "get_weather", "arguments": {"city": "Shanghai"}}</tool_call>
    """

    success, result = parse_response(text)
    print("success:", success)
    print("result:", result)