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

        # ==== LLM Settings ====
        self.model = model          # Model name
        self.provider = provider    # Model provider
        self.temperature = temperature  # Sampling temperature
        assert infer_mode in ["prompt", "fc"]  # Inference mode (prompt: Tool Use via prompts, fc: Tool Use via Tool/Function interface)
        self.infer_mode = infer_mode
        self.enable_thinking = enable_thinking
        self.api_key = api_key
        self.base_url = base_url

        # ==== Run Settings ====
        self.max_steps = max_steps  # Maximum run steps

        # ==== Runtime State ====
        self.messages = []          # Conversation history
        self.current_observation = None
        self.current_info = None
        self.total_reward = 0.0
        self.terminated = False     # Whether environment has ended (normally)
        self.truncated = False      # Whether environment ended via truncation
        self.step_count = 0         # Number of steps executed

        # ==== Trajectory Recording ====
        self.trajectory = []        # Store detailed execution information for each step

    def reset(self, task_index=None):
        """
        Reset environment and conversation history
        """
        # 重置环境，获取初始观察和额外信息
        observation, info = self.env.reset(task_index=task_index)

        # 获取环境介绍及可用工具, 构建system prompt
        self.tools = info["tools"]
        self.user_tools = info.get("user_tools", [])
        # Consider both non_conversation and conversation modes
        if self.env_name in ["tau_bench_retail", "tau_bench_airline", "custom_conversation", "conv_custom_wo_reward", "tau2_telecom"] :
            system_prompt = conversational_system_prompt
        elif self.env_name in ["custom_non_conversation", "bfcl"]:
            system_prompt = non_conversational_system_prompt 
        else:
            raise RuntimeError(f"Unknown env_name: {self.env_name}")  
        
        # If env introduction exists, add to system prompt  
        if info["env_introduction"]:
            system_prompt = f"{system_prompt}\n\nThe following is an introduction to the current environment:\n{info['env_introduction']}"       
        
        # In Prompt mode, merge tool information into system prompt
        if self.infer_mode == "prompt":
            system_prompt = merge_tools_into_system_prompt(system_prompt=system_prompt, tools=info["tools"])

        # task_info (for log saving)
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


        # Initialize message history
        self.messages = [{"role": "system", "content": system_prompt}]
        self.current_observation = deepcopy(observation)
        self.current_info = deepcopy(info)
        self.total_reward = 0.0
        self.terminated = False
        self.truncated = False
        self.user_messages = None
        self.step_count = 0
        self.trajectory = []

        # Add initial observation to messages list (user role)
        if isinstance(observation, dict) and "content" in observation:
            self.messages.append({"role": "user", "content": observation["content"]})
        else:
            self.messages.append({"role": "user", "content": str(observation)})

        # Record initial trajectory information
        self.trajectory.append({
            "step": self.step_count,
            "observation": observation,
            # "info": info,
        })

        return observation, info

    def step(self):
        """
        Execute one environment step:
        1) Use current messages to call LLM to generate response
        2) Pass LLM response as action to env.step
        3) Update conversation history, accumulated rewards, trajectory, etc.
        Returns: (observation, reward, terminated, truncated, info, action)
        """

        # ==== Check if environment has ended ====
        if self.terminated or self.truncated:
            raise RuntimeError("Environment already finished. Please reset before calling step again.")

        # ==== 1) Call LLM inference ====
        # Note: Response parsing is done in env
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
            # FC mode: Can directly output (reasoning_content, tool_calls, content) (dict)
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
        # # ==== Parse action ====
        # action = self._parse_action(raw_response)
        

        # ==== Add model output to conversation history ====
        if self.infer_mode == "prompt":
            message = {"role": "assistant", "content": raw_response}
        else:
            message = {"role": "assistant", "content": raw_response["content"]}
            if raw_response["tool_calls"]:
                message["tool_calls"] = raw_response["tool_calls"]
            if raw_response["reasoning_content"]:
                message["reasoning_content"] = raw_response["reasoning_content"]
        self.messages.append(message)

        # ==== 2) Execute one environment step ====
        if raw_response == '':  # Special handling
            print("raw_response is empty, please check the model")
            observation, reward, terminated, truncated, info = "action is empty, please check the model", 0, True, True, {"action": ""}
        else:
            observation, reward, terminated, truncated, info = self.env.step(action=raw_response)
            action = info["action"]
        print("action:", action)
        print("observation:", observation)

        # ==== 3) Update internal state ====
        self.step_count += 1
        self.total_reward += float(reward or 0.0)
        self.current_observation = observation
        self.current_info = info
        self.terminated = bool(terminated)
        self.truncated = bool(truncated)

        # ==== Add new observation to conversation history ====
        if observation["type"] == "tool":
            # Prompt mode: role cannot be tool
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

        # ==== Record trajectory ====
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
        Loop step from reset until:
        - terminated is True, or
        - truncated is True, or
        - max_steps is reached
        Returns execution result dictionary
        """
        max_steps = max_steps if max_steps is not None else self.max_steps

        # ==== Initialize environment ====
        self.reset(task_index=task_index)

        # ==== Loop execution ====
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
        
