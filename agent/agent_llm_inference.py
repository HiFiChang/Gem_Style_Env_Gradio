"""
Used for simulating action agent inference
"""
import os
import re
import uuid
import json
import time
from openai import OpenAI
from typing import List, Dict, Any, Tuple, Optional




def transform_output(data):
    """
    Parse <tool_call> section in content to tool_calls structure, preserving other text
    """
    content = data.get('content', '')
    
    # Use regex to match content within <tool_call> ... </tool_call>
    tool_call_pattern = re.compile(r'<tool_call>(.*?)</tool_call>', re.S)
    matches = tool_call_pattern.findall(content)

    tool_calls_list = []

    for match in matches:
        # Match function name
        func_match = re.search(r'<function=([^>]+)>', match)
        if not func_match:
            continue
        func_name = func_match.group(1).strip()

        # Match all parameters
        param_match = re.findall(r'<parameter=([^>]+)>\s*([\s\S]*?)\s*</parameter>', match)
        params_dict = {}
        for key, value in param_match:
            params_dict[key.strip()] = value.strip()

        tool_calls_list.append({
            'id': f'call_{uuid.uuid4().hex}',
            'type': 'function',
            'function': {
                'name': func_name,
                'arguments': json.dumps(params_dict, ensure_ascii=False)
            }
        })

    # Remove all <tool_call> ... </tool_call> content, preserving remaining text
    cleaned_content = tool_call_pattern.sub('', content).strip()

    # Construct new data
    new_data = data.copy()
    new_data['tool_calls'] = tool_calls_list
    new_data['content'] = cleaned_content

    return new_data



def llm_inference_prompt(
    model: str, 
    provider: str,
    messages: List[Dict[str, Any]], 
    temperature: float = None,
    api_key: str | None = None,
    base_url: str | None = None,
    ) -> str:
    """
    Non-streaming call
    """
    if provider == "openai":
        client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"), base_url=base_url or os.getenv("OPENAI_BASE_URL"))
    else:
        raise ValueError(f"Invalid provider: {provider}.")
    retries = 0
    max_retries = 10
    while retries < max_retries:
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                stream=False,
                temperature=temperature,
                max_tokens=10000,
                n=1,
            )

            reasoning_content = response.choices[0].message.reasoning_content
            content = response.choices[0].message.content
            if reasoning_content:
                reasoning_content = reasoning_content.strip()
                content = f"<think>\n{reasoning_content}\n</think>\n\n{content}"
            return content

        except Exception as e:
            print(f"Something wrong: {e}. Retrying in {retries * 10 + 10} seconds...")
            time.sleep(retries * 10)
            
            retries += 1
            
    print(f"Failed to get response after {max_retries} retries.")
    return ''

def llm_stream_inference_prompt(
    model: str,
    provider: str,
    messages: List[Dict[str, Any]],
    temperature: float = None,
    enable_thinking: bool = False,
    api_key: str | None = None,
    base_url: str | None = None,
) -> str:
    """
    Streaming call
    """
    if provider == "openai":
        client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"), base_url=base_url or os.getenv("OPENAI_BASE_URL"))
    else:
        raise ValueError(f"Invalid provider: {provider}")

    retries = 0
    max_retries = 10
    max_tokens = 10000
    while retries < max_retries:
        params = {
            "model": model,
            "messages": messages,
            "stream": True,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": enable_thinking}},
            "n": 1
        }
        try:
            completion = client.chat.completions.create(**params)

            reasoning_content = ""
            content = ""

            for chunk in completion:
                if not getattr(chunk, "choices", None):
                    continue

                choice = chunk.choices[0]
                delta = choice.delta

                # 累积 reasoning_content
                if hasattr(delta, "reasoning_content") and delta.reasoning_content:
                    reasoning_content += delta.reasoning_content

                # 累积 content
                if hasattr(delta, "content") and delta.content:
                    content += delta.content

            reasoning_content = reasoning_content.strip()
            content = content.strip()

            # Handle <think> in content
            if not reasoning_content and content and '</think>' in content:
                reasoning_content = content.split('</think>')[0].strip()
                if '<think>' in reasoning_content:
                    reasoning_content = reasoning_content.split('<think>')[1].strip()
                content = content.split('</think>')[1].strip()
            
            # If reasoning_content is not empty, insert it before content (Qwen3 Template Style) 
            if reasoning_content:
                content = f"<think>\n{reasoning_content}\n</think>\n\n{content}"

            if content == "":
                raise ValueError("content is empty.")
            return content
        
        except Exception as e:
            print(f"Something wrong: {e}. Retrying in {retries * 10 + 10} seconds...")
            time.sleep(retries * 10)
            if retries >= 5:
                max_tokens = 5000
                print(f"max_tokens: {max_tokens}")
            retries += 1

    print(f"Failed to get response after {max_retries} retries.")
    return ""

def llm_stream_inference_fc(
    model: str,
    provider: str,
    messages: List[Dict[str, Any]],
    temperature: float = None,
    tools: Optional[List[Dict]] = None,
    enable_thinking: bool = False,
    api_key: str | None = None,
    base_url: str | None = None,
) -> Dict[str, Any]:
    """
    Inference via official Model's Tool interface (streaming call)
    Return structure:
    {
        "reasoning_content": str,
        "tool_calls": list,
        "content": str
    }
    """
    if provider == "openai":
        client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"), base_url=base_url or os.getenv("OPENAI_BASE_URL"))
    else:
        raise ValueError(f"Invalid provider: {provider}")

    retries = 0
    max_retries = 10
    while retries < max_retries:
        try:
            if tools:
                completion = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    stream=True,
                    temperature=temperature,
                    max_tokens=10000,
                    tools=tools,
                    tool_choice="auto",
                    top_p=0.95,
                    n=1,
                    extra_body={"chat_template_kwargs": {"enable_thinking": enable_thinking}}
                )
            else:
                completion = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    stream=True,
                    temperature=temperature,
                    max_tokens=10000,
                    n=1,
                    extra_body={"chat_template_kwargs": {"enable_thinking": enable_thinking}}
                )

            reasoning_content = ""
            content = ""
            # Accumulate tool calls by index
            tool_calls_accum: Dict[int, Dict[str, Any]] = {}

            for chunk in completion:
                if not getattr(chunk, "choices", None):
                    continue

                choice = chunk.choices[0]
                delta = choice.delta

                # 累积 reasoning_content
                if hasattr(delta, "reasoning_content") and delta.reasoning_content:
                    reasoning_content += delta.reasoning_content

                # 累积 content
                if hasattr(delta, "content") and delta.content:
                    content += delta.content

                # Accumulate tool call information
                if hasattr(delta, "tool_calls") and delta.tool_calls:
                    for tool_call in delta.tool_calls:
                        idx = tool_call.index
                        if idx not in tool_calls_accum:
                            tool_calls_accum[idx] = {
                                "id": tool_call.id or "",
                                "type": tool_call.type or "function",
                                "function": {
                                    "name": "",
                                    "arguments": ""
                                }
                            }
                        if tool_call.id:
                            tool_calls_accum[idx]["id"] = tool_call.id
                        if tool_call.type:
                            tool_calls_accum[idx]["type"] = tool_call.type
                        if tool_call.function:
                            if tool_call.function.name:
                                tool_calls_accum[idx]["function"]["name"] += tool_call.function.name
                            if tool_call.function.arguments:
                                tool_calls_accum[idx]["function"]["arguments"] += tool_call.function.arguments

            # Final tool_calls
            tool_calls = list(tool_calls_accum.values())
            if len(tool_calls) > 1:
                print("warning: more than one tool_call, only keep the first one.")
                tool_calls = [tool_calls[0]]

            # Handle <think> in content
            if not reasoning_content and content and '</think>' in content:
                reasoning_content = content.split('</think>')[0].strip()
                if '<think>' in reasoning_content:
                    reasoning_content = reasoning_content.split('<think>')[1].strip()
                content = content.split('</think>')[1].strip()
                
            if not content and not tool_calls and not reasoning_content:
                raise ValueError("all content is empty.")
        
            result = {
                "reasoning_content": reasoning_content,
                "tool_calls": tool_calls,
                "content": content
            }
            
            # if '<tool_call>' in content and '</tool_call>' in content:
            #     result = transform_output(result)
            return result
        
        except Exception as e:
            print(f"Something wrong: {e}. Retrying in {retries * 10 + 10} seconds...")
            time.sleep(retries * 10)
            retries += 1

    print(f"Failed to get response after {max_retries} retries.")
    return {"reasoning_content": "", "tool_calls": [], "content": ""}





if __name__ == "__main__":
    # Example call
    msgs = [
        {"role": "system", "content": "You are an AI. Answer in Chinese."},
        {"role": "user", "content": "How's the weather in Hangzhou"}
    ]

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_current_weather",
                "description": "Get current weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "城市名称"}
                    },
                    "required": ["city"]
                }
            }
        }
    ]

    model = "gpt-41-0414-global"
    provider = "openai"
    result = llm_stream_inference_fc(
        model=model, 
        provider=provider, 
        messages=msgs, 
        tools=tools,
    )
    print(result)
    # result = transform_output(result)
    # print(result)
    # tool_call_id = result['tool_calls'][0]['id']
    # tool_name = result['tool_calls'][0]['function']['name']
    # msgs.append({'role': 'assistant', 'tool_calls': result['tool_calls'], 'content': result['content']})
    # msgs.append({'role': 'user','tool_call_id': tool_call_id, 'name': tool_name ,'content':  "天气晴朗"})
    # print(json.dumps(msgs, indent=4, ensure_ascii=False))
    # result = llm_stream_inference_fc(model=model, provider=provider, messages=msgs, tools=tools)
    # print(result)
    # msgs.append({'role': 'assistant', 'content': result['content']})
    # msgs.append({'role': 'user', 'content':  "北京呢"})
    # result = llm_stream_inference(model=model,  provider=provider, messages=msgs, tools=tools)
    # print(result)
