# base_env.py
import os
import json
import random
import traceback
from copy import deepcopy

from gem_custom_env.utils.env_util import (
    init_env_class,
    init_env_instance,
    get_state_diff,
    get_state_info,
    run_check_function,
)
from gem_custom_env.utils.parse_util import parse_response, parse_action




class BaseCustomEnv:
    """
    自定义环境基类：
    - 管理任务数据集与环境数据集加载
    - 提供 reset / step 流程
    - 记录轨迹和计算奖励
    子类需要实现抽象方法 (构造提示、初始observation、终止条件等)
    """

    def __init__(self, mode, env_items_path=None, task_items_path=None):
        self.mode = mode

        # 加载任务数据集与环境数据集
        if task_items_path is not None:
            self.task_items = json.load(open(task_items_path, encoding="utf-8"))
            print(f"Ignore the mode {self.mode}.\nLoad task_items from {task_items_path}, total {len(self.task_items)} tasks!")
        else:
            self.task_items = self.load_task_items()
        if env_items_path is not None:
            self.env_items = json.load(open(env_items_path, encoding="utf-8"))
            print(f"Load env_items from {env_items_path}, total {len(self.env_items)} envs!")
        else:
            self.env_items = self.load_env_items()

        # 初始化日志和环境状态
        self.reset_attributes()

    # ==============================
    # 数据加载方法
    # ==============================

    def load_env_items(self):
        """加载环境数据集"""
        folder_path = os.path.join(os.path.dirname(__file__), "data")
        env_items_path = os.path.join(folder_path, "env_v1_85_brief.json")
        with open(env_items_path, encoding="utf-8") as f:
            env_items = json.load(f)

        print(f"Load {len(env_items)} envs from {env_items_path}!")
        return env_items


    def load_task_items(self):
        """加载任务数据集"""
        folder_path = os.path.join(os.path.dirname(__file__), "data")

        if self.mode == "eval":
            task_items_path = os.path.join(folder_path, "all_pass_tasks_eval_148.json")
        elif self.mode == "train":
            task_items_path = os.path.join(folder_path, "task_v2_gpt5_2550_w_checklist.json")
        else:
            raise ValueError("mode must be eval or train")

        with open(task_items_path, encoding="utf-8") as f:
            task_items = json.load(f)

        print(f"Load {len(task_items)} tasks from {task_items_path}!")
        return task_items

    # ==============================
    # 状态重置
    # ==============================

    def reset_attributes(self):
        """重置类属性（日志与环境状态）"""
        # 日志相关
        self.current_step = 0
        self.trajectory = []

        # 环境相关
        self.env_item = None
        self.env_class = None
        self.env_instance = None
        self.system_prompt = None

        # Scenario相关（初始状态、任务项、检查函数等）
        self.init_config = None
        self.init_state = None
        self.pred_final_state = None
        self.task_item = None
        self.checklist_with_func = None


    def reset(self, seed=None, task_index=None):
        """重置环境并返回初始 observation + 工具信息 + 任务信息"""
        self.reset_attributes()

        if seed is not None:
            random.seed(seed)

        # ==== 随机选择任务或加载指定任务 ====
        if task_index is None:
            task_index = random.randrange(0, len(self.task_items))

        self.task_item = self.task_items[task_index]
        self.checklist_with_func = self.task_item.get("checklist_with_func", [])
        self.task_id = self.task_item["task_id"]
        self.env_id = self.task_item["env_id"]
        self.init_config = self.task_item["init_config"]

        # ==== 加载环境与实例 ====
        self.load_env_and_instance(env_id=self.env_id, init_config=self.init_config)
        # ==== 构造系统提示 ====
        self.env_introduction = self.construct_env_introduction(env_item=self.env_item)
        # ==== 获取工具列表 ====
        self.tools = deepcopy(self.env_item["tools"])
        # ==== 获取初始 Observation ====
        init_observation = self.get_initial_observation(task_item=self.task_item)

        info = deepcopy({"env_introduction": self.env_introduction, "tools": self.tools, "task": self.task_item})
        return init_observation, info


    # ==============================
    # 加载环境并初始化实例
    # ==============================
    
    def load_env_and_instance(self, env_id: int, init_config: dict):
        """根据 env_id 加载环境并初始化实例"""
        self.env_item = self.env_items[env_id]
        env_class_code = self.env_item["env_class_code"]
        env_class_name = self.task_item["env_class_name"]
        # 初始化环境类与实例
        self.env_class = init_env_class(env_class_code, env_class_name)
        self.env_instance = init_env_instance(self.env_class, init_config)
        # 保存初始状态
        self.init_state = get_state_info(self.env_instance)
        # 初始轨迹记录
        self.trajectory.append({
            "step": 0,
            "state_snapshot": deepcopy(self.init_state)
        })

    # ==============================
    # 环境交互 step
    # ==============================

    def step(self, action: str | dict):
        """执行一步环境交互, 返回 observation, reward, terminated, truncated, info"""
        raw_response = deepcopy(action)
        
        observation, reward, terminated, truncated, info = None, 0.0, False, False, {"action": raw_response}
        

        # ==== 0. 解析 response 成 action dict ====
        # str的response需要额外解析为struct_response
        if isinstance(raw_response, str):
            parse_success, struct_response = self._parse_response(text_response=raw_response)
            if not parse_success:
                observation = {"type": "user", "content": "Error: Failed to parse response to struct response"}
                self._record_step(action, observation, terminated, reward)
                return observation, reward, terminated, truncated, info
        else:
            struct_response = raw_response
        
        parse_success, action = self._parse_action(struct_response)
        if not parse_success:
            observation = {"type": "user", "content": "Error: Failed to parse response to action"}
            self._record_step(action, observation, terminated, reward)
            return observation, reward, terminated, truncated, info
    
        info.update({"action": action})
        
        # ==== 1. 检查动作有效性 ====
        if not self.check_vaild_action(action=action):
            observation = {"type": "user", "content": "Error: Invalid action"}
            self._record_step(action, observation, terminated, reward)
            return observation, reward, terminated, truncated, info

        # ==== 2. 判断是否为终止动作 ====
        if self.is_action_terminated(action):
            observation = {"type": "user", "content": "Task finished"}
            terminated = True
            self.pred_final_state = get_state_info(self.env_instance)
            reward = self.calculate_reward(self.checklist_with_func, self.init_state, self.pred_final_state)
            self._record_step(action, observation, terminated, reward)
            
            if hasattr(self, "user_agent"):
                user_messages = self.user_agent.get_messages()
                info.update({"user_messages": user_messages})
            
            return observation, reward, terminated, truncated, info

        try:
            # ==== 3. 调用环境方法 ====
            if action["name"] == "chat_with_user":
                observation = {"type": "user", "content": self.user_agent.user_step(agent_response=action["arguments"]["content"])}
            else:
                observation = {"type": "tool", "content": f"{getattr(self.env_instance, action['name'])(**action['arguments'])}"}
            
            # ==== 4. 判断是否为终止observation ====
            if self.is_observation_terminated(action, observation):
                terminated = True
                # 一旦结束, 记录最终状态快照并计算奖励
                self.pred_final_state = get_state_info(self.env_instance)
                reward = self.calculate_reward(self.checklist_with_func, self.init_state, self.pred_final_state)

            # ==== 5. 记录并返回 ====
            self._record_step(action, observation, terminated, reward)
            
            if terminated or truncated:
                if hasattr(self, "user_agent"):
                    user_messages = self.user_agent.get_messages()
                    info.update({"user_messages": user_messages})
            
            return observation, reward, terminated, truncated, info

        except Exception:
            # 捕获执行异常并终止
            error_log = traceback.format_exc()
            observation = {"type": "user", "content": "Error: <Exception>\n" + error_log}
            terminated = True
            self._record_step(action, observation, terminated, reward)
            return observation, reward, terminated, truncated, info

    # ==============================
    # 工具方法
    # ==============================
    
    def _record_step(self, action, observation, terminated, reward):
        """记录当前步轨迹"""
        last_state = self.trajectory[-1]["state_snapshot"]
        current_state = get_state_info(self.env_instance)
        state_diff = get_state_diff(last_state, current_state)
        self.trajectory.append({
            "step": self.current_step,
            "action": action,
            "observation": observation,
            "terminated": terminated,
            "reward": reward,
            "state_snapshot": current_state,
            "state_diff": state_diff
        })
    

    def _parse_response(self, text_response: str):
        """解析 LLM 输出（字符串形式）为 action 格式"""
        # 1. 尝试从raw_response中解析出结构化的action
        parse_success, struct_response = parse_response(text_response)
        return parse_success, struct_response

    def _parse_action(self, struct_response: dict):
        """解析struct_response 为 action"""
        parse_success, action = parse_action(struct_response)
        return parse_success, action
    
    
    def check_vaild_action(self, action: dict):
        """检查动作的有效性"""
        # 动作名称检查 (必须是环境方法或者chat_with_user)
        method_name = action.get("name")
        if not (hasattr(self.env_instance, method_name) or method_name == "chat_with_user"):
            return False
        # 动作参数检查
        params = action.get("arguments", {})
        if not isinstance(params, dict) or (method_name == "chat_with_user" and "content" not in params):
            return False
        return True
        

    def calculate_reward(self, checklist_with_func: list, init_state: dict, pred_final_state: dict) -> float:
        """基于最终状态进行奖励计算"""
        if not checklist_with_func:
            return 0.0

        checklist_with_func_result = []

        for check_item in checklist_with_func:
            check_func_str = check_item["check_func"]
            success, result, error = run_check_function(
                func_code=check_func_str,
                init_state=init_state,
                final_state=pred_final_state
            )
            new_check_item = deepcopy(check_item)
            new_check_item["check_func_result"] = {"success": success, "result": result, "error": error}
            checklist_with_func_result.append(new_check_item)

        check_avg_result = round(
            sum([item["check_func_result"]["result"] for item in checklist_with_func_result if item["check_func_result"]["result"] is not None])
            / len(checklist_with_func_result),
            4
        )

        return check_avg_result

    def construct_env_introduction(self, env_item: dict):
        """返回env的介绍"""
        # 环境介绍
        env_brief_intro = env_item["environment_introduction"]
        # 环境规则
        env_rule_str = ""
        for rule in env_item.get("constraints_rules", []):
            env_rule_str += "- " + rule + "\n"
        env_introduction = f"# Environment Information\n\n## Brief Introduction:  \n{env_brief_intro}\n\n## Environment Rules / Constraints:  \n{env_rule_str}"
        return env_introduction


    # ==============================
    # 抽象方法（由子类实现）
    # ==============================

    def get_initial_observation(self, task_item: dict):
        """
        获取初始observation,一般来说:
        单轮多步的initial observation就是任务
        多轮多步的initial observation是user的初始对话
        """
        raise NotImplementedError

    def is_action_terminated(self, action: dict):
        """
        由Action Agent主动发起的轨迹结束请求
        常见于单轮多步,由于没有user-agent交互,结束的权限交给action agent
        """
        raise NotImplementedError

    def is_observation_terminated(self, action: dict, observation: str):
        """
        由环境返回的轨迹Observation结束信息
        常见于多轮多步,由于有user-agent交互,结束的权限交给环境(user主动结束)
        """
        raise NotImplementedError