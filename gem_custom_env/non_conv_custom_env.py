# non_conv_custom_env.py
from .base_custom_env import BaseCustomEnv

class NonConvCustomEnv(BaseCustomEnv):
    def __init__(self, mode, env_items_path=None, task_items_path=None):
        super().__init__(mode=mode, env_items_path=env_items_path, task_items_path=task_items_path)
        
    def get_initial_observation(self, task_item: dict):
        return f"{task_item['task']}"

    def is_action_terminated(self, action: dict):
        if action["name"] == "chat_with_user":
            if 'Task Completed' not in action["arguments"]['content']:
                print('warning: Task Completed not in action["arguments"]["content"]')
            return True
        return False

    def is_observation_terminated(self, action: dict, observation: str):
        return False  # Non-conversation mode doesn't need observation termination
