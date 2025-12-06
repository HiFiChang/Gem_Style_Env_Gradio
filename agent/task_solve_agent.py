import json
from copy import deepcopy
from agent.system_prompt_util import conversational_system_prompt, non_conversational_system_prompt,  merge_tools_into_system_prompt
from agent.agent_llm_inference import llm_stream_inference_fc, llm_stream_inference_prompt


class TaskSolveAgent:
    def __init__(
        self,
        env_name,
        env,
        model,
        provider,
        temperature,
        infer_mode,
        max_steps,
        enable_thinking,
        api_key=None,
        base_url=None,
    ):
        self.env_name = env_name
        self.env = env

        # ==== LLM 设置 ====
        self.model = model          # 模型名称
        self.provider = provider    # 模型提供商
        self.temperature = temperature  # 采样温度
        assert infer_mode in ["prompt", "fc"]  # 推理模式 (prompt: 通过提示进行Tool Use，fc: 通过Tool/Function接口进行Tool Use)
        self.infer_mode = infer_mode
        self.enable_thinking = enable_thinking
        self.api_key = api_key
        self.base_url = base_url

        # ==== 运行设置 ====
        self.max_steps = max_steps  # 最大运行步数

        # ==== 运行态 ====
        self.messages = []          # 对话历史
        self.current_observation = None
        self.current_info = None
        self.total_reward = 0.0
        self.terminated = False     # 环境是否已结束（正常）
        self.truncated = False      # 环境是否截断结束
        self.step_count = 0         # 已执行步数

        # ==== 轨迹记录 ====
        self.trajectory = []        # 存储每一步的详细执行信息

    def reset(self, task_index=None):
        """
        重置环境与对话历史
        """
        # 重置环境，获取初始观察和额外信息
        observation, info = self.env.reset(task_index=task_index)

        # 获取环境介绍及可用工具, 构建system prompt
        self.tools = info["tools"]
        self.user_tools = info.get("user_tools", [])
        # 考虑non_conversation和conversation两种模式
        if self.env_name in ["tau_bench_retail", "tau_bench_airline", "custom_conversation", "conv_custom_wo_reward", "tau2_telecom"] :
            system_prompt = conversational_system_prompt
        elif self.env_name in ["custom_non_conversation", "bfcl"]:
            system_prompt = non_conversational_system_prompt 
        else:
            raise RuntimeError(f"Unknown env_name: {self.env_name}")  
        
        # 如果有env介绍，则添加到system prompt  
        if info["env_introduction"]:
            system_prompt = f"{system_prompt}\n\nThe following is an introduction to the current environment:\n{info['env_introduction']}"       
        
        # Prompt模式下, 将工具信息合并到系统提示中
        if self.infer_mode == "prompt":
            system_prompt = merge_tools_into_system_prompt(system_prompt=system_prompt, tools=info["tools"])

        # task_info (用于日志保存)
        task_item = deepcopy(info["task"])
        if self.env_name in ["tau_bench_retail", "tau_bench_airline"]:
            self.task_info = {"user_id": task_item.user_id, "instruction": task_item.instruction}
        elif self.env_name in ["custom_non_conversation", "custom_conversation", "custom_non_conversation_with_task_judge", "conv_custom_wo_reward"]:
            self.task_info = {"env_id": task_item["env_id"], "task_id": task_item["task_id"], "task": task_item["task"]}
        elif self.env_name in ["bfcl"]:
            self.task_info = {"id": task_item["id"], "questions": task_item["questions"], "involved_classes": task_item["involved_classes"]}
        elif self.env_name in ["tau2_telecom"]:
            self.task_info = {"id": task_item["id"], "user_scenario": task_item["user_scenario"]}
        else:
            raise RuntimeError(f"Unknown env_name: {self.env_name}")


        # 初始化消息历史
        self.messages = [{"role": "system", "content": system_prompt}]
        self.current_observation = deepcopy(observation)
        self.current_info = deepcopy(info)
        self.total_reward = 0.0
        self.terminated = False
        self.truncated = False
        self.user_messages = None
        self.step_count = 0
        self.trajectory = []

        # 将初始观察加入 messages 列表（用户角色）
        if isinstance(observation, dict) and "content" in observation:
            self.messages.append({"role": "user", "content": observation["content"]})
        else:
            self.messages.append({"role": "user", "content": str(observation)})

        # 记录初始轨迹信息
        self.trajectory.append({
            "step": self.step_count,
            "observation": observation,
            # "info": info,
        })

        return observation, info

    def step(self):
        """
        执行一个环境步：
        1) 使用当前 messages 调用 LLM 生成回复
        2) 将 LLM 回复作为 action 传入 env.step
        3) 更新对话历史、累计奖励、轨迹等
        返回：(observation, reward, terminated, truncated, info, action)
        """

        # ==== 判断环境是否已结束 ====
        if self.terminated or self.truncated:
            raise RuntimeError("Environment already finished. Please reset before calling step again.")

        # ==== 1) 调用 LLM 推理 ====
        # Note: 在env里进行response解析
        if self.infer_mode == "prompt":
            # Prompt模式: 输出 LLM 文本 (str)
            raw_response = llm_stream_inference_prompt(
                model=self.model,
                provider=self.provider,
                messages=self.messages,
                temperature=self.temperature,
                enable_thinking=self.enable_thinking,
                api_key=self.api_key,
                base_url=self.base_url,
            )
        else:
            # FC模式: 可以直接输出(reasoning_content, tool_calls, content) (dict)
            raw_response = llm_stream_inference_fc(
                model=self.model,
                provider=self.provider,
                messages=self.messages,
                temperature=self.temperature,
                tools=self.tools,
                enable_thinking=self.enable_thinking,
                api_key=self.api_key,
                base_url=self.base_url,
            )
        # print("raw_response:", raw_response)
        # # ==== 解析 action ====
        # action = self._parse_action(raw_response)
        

        # ==== 将模型输出加入对话历史 ====
        if self.infer_mode == "prompt":
            message = {"role": "assistant", "content": raw_response}
        else:
            message = {"role": "assistant", "content": raw_response["content"]}
            if raw_response["tool_calls"]:
                message["tool_calls"] = raw_response["tool_calls"]
            if raw_response["reasoning_content"]:
                message["reasoning_content"] = raw_response["reasoning_content"]
        self.messages.append(message)

        # ==== 2) 执行环境一步 ====
        if raw_response == '':  # 特殊处理
            print("raw_response is empty, please check the model")
            observation, reward, terminated, truncated, info = "action is empty, please check the model", 0, True, True, {"action": ""}
        else:
            observation, reward, terminated, truncated, info = self.env.step(action=raw_response)
            action = info["action"]
        print("action:", action)
        print("observation:", observation)

        # ==== 3) 更新内部状态 ====
        self.step_count += 1
        self.total_reward += float(reward or 0.0)
        self.current_observation = observation
        self.current_info = info
        self.terminated = bool(terminated)
        self.truncated = bool(truncated)

        # ==== 添加新的观察到对话历史 ====
        if observation["type"] == "tool":
            # Prompt 模式: 不允许 role 为 tool
            if self.infer_mode == "prompt":
                observation = f"<tool_response>\n{observation['content']}\n</tool_response>"  # Qwen3 Tool Response Template Style
                self.messages.append({"role": "user", "content": observation})
            # FC 模式: 允许 role 为 tool
            else: 
                if len(raw_response["tool_calls"]) < 1:
                    import pdb; pdb.set_trace()
                    print("!!!!!! raw_response['tool_calls'] is empty, please check the model")
                    self.messages.append({"role": "user", "content": observation["content"]})
                else:
                    tool_call_id = raw_response["tool_calls"][0]['id']
                    self.messages.append({"role": "tool", "tool_call_id": tool_call_id, "content": observation["content"]})
        else:
            self.messages.append({"role": "user", "content": observation["content"]})

        # ==== 记录轨迹 ====
        self.trajectory.append({
            "step": self.step_count,
            "action": action,
            "observation": observation,
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
            # "info": info,
        })
        if "user_messages" in info:
            self.user_messages = info["user_messages"]
        return observation, reward, terminated, truncated, info, action

    def run(self, task_index=None, max_steps=None):
        """
        从 reset 开始循环 step,直到:
        - terminated 为 True, 或
        - truncated 为 True, 或
        - 达到 max_steps
        返回执行结果字典
        """
        max_steps = max_steps if max_steps is not None else self.max_steps

        # ==== 初始化环境 ====
        self.reset(task_index=task_index)

        # ==== 循环执行 ====
        while (not self.terminated) and (not self.truncated) and (self.step_count < max_steps):
            self.step()

        # ==== 汇总结果 ====
        result = {
            "task_info" : self.task_info,
            "tools": self.tools,
            "user_tools": self.user_tools,
            "messages": self.messages,
            "user_messages": self.user_messages,
            "trajectory": self.trajectory,
            "total_reward": self.total_reward,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "final_observation": self.current_observation,
            "final_info": self.current_info,
            "steps": self.step_count,
        }

        return result
        
